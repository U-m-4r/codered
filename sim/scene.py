"""The simulated workspace: a Unitree G1 that is free to fall, a table, three cubes and three bins, many copies side by side.

NVIDIA's Agile walking policy drives the 12 leg joints (walking and balancing); waist, arms and hands follow our plans or GR00T.
World axes equal the robot frame of the waypoint files inside every copy (x forward, y left, z up); the robot sorts from (0, 0).
Import only after the simulator has been launched.
"""
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path
from isaaclab_assets.robots.unitree import G1_29DOF_CFG
from isaaclab_physx.renderers import IsaacRtxRendererCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg
from steady import Steady
from layout import COLOURS, CUBE, HIP_HEIGHT, JOINTS, LEG_JOINTS, PHYSICS_HZ, TABLE_EDGE, TABLE_TOP, write_bin_usd

RGB = dict(red=(0.80, 0.05, 0.05), green=(0.05, 0.55, 0.10), blue=(0.05, 0.15, 0.75))
CUBE_KG, FRICTION = 0.08, 1.0
AGILE = f"{ISAACLAB_NUCLEUS_DIR}/Policies/Agile/agile_locomotion.pt"
LEGS = [".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_.*_joint"]
SEEN = [".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint", *LEGS, "waist_.*_joint"]
POLICY_EVERY = 4                                         # physics steps (200 Hz) per answer of the walking policy (50 Hz)
PLACE_X = 0.03                                           # the body tends to sway back, out of reach of the bins, so it stands this much closer than the plans assume; the arms make up for it
STOP_SHORT = 0.12                                        # the policy ignores very slow commands and stops this far before the goal (arms in the waiting pose)
# Isaac Lab allows the fingers 300 N m; these are the real motors' limits from Unitree's own robot file.
_HANDS = ImplicitActuatorCfg(joint_names_expr=[".*_hand_.*"], stiffness=20.0, damping=1.0, armature=0.001, joint_effort_limit={".*_hand_thumb_0_joint": 2.45, ".*_hand_(index|middle)_.*": 1.4, ".*_hand_thumb_[12]_joint": 1.4})


def _cube(c):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube_" + c,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.2 * (COLOURS.index(c) - 1), TABLE_TOP + CUBE / 2)),
        spawn=sim_utils.CuboidCfg(
            size=(CUBE,) * 3, rigid_props=PhysxRigidBodyCfg(solver_position_iteration_count=16, max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=CUBE_KG), collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=PhysxRigidBodyMaterialCfg(static_friction=FRICTION, dynamic_friction=FRICTION, friction_combine_mode="max"),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=RGB[c], roughness=0.6)))


def _bin(c):
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/bin_" + c,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(0.545, 0.2 * (COLOURS.index(c) - 1), TABLE_TOP)),
                          spawn=sim_utils.UsdFileCfg(usd_path=write_bin_usd(c, RGB[c])))


@configclass
class SortSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())      # default grip (0.5): with a grippier floor the walking policy falls
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1400.0, color=(0.9, 0.9, 0.9)))
    table = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/table", init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_EDGE + 0.4, 0.0, TABLE_TOP - 0.02)),
                         spawn=sim_utils.CuboidCfg(size=(0.80, 1.40, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                                                   visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.47, 0.38), roughness=0.8)))
    robot: ArticulationCfg = replace(G1_29DOF_CFG, prim_path="{ENV_REGEX_NS}/Robot", actuators={**{k: v for k, v in G1_29DOF_CFG.actuators.items() if k != "hands"}, "hands": _HANDS})
    cube_red, cube_green, cube_blue = (_cube(c) for c in COLOURS)
    bin_red, bin_green, bin_blue = (_bin(c) for c in COLOURS)


class Workspace:
    def __init__(self, sim, num_envs, scene_cfg=SortSceneCfg):
        self.sim = sim
        self.scene = InteractiveScene(scene_cfg(num_envs=num_envs, env_spacing=4.0))
        sim.reset()
        self.n, self.dt, self.dev = num_envs, sim.get_physics_dt(), sim.device
        self.robot, self.origins = self.scene["robot"], self.scene.env_origins
        self.ids = [self.robot.joint_names.index(j) for j in JOINTS]
        self.legs, self.seen = self.robot.find_joints(LEGS)[0], self.robot.find_joints(SEEN)[0]
        self.leg_ids = [self.robot.joint_names.index(j) for j in LEG_JOINTS]
        self.default = self.robot.data.default_joint_pos.torch.clone()
        self.policy = torch.jit.load(retrieve_file_path(AGILE), map_location=self.dev).eval()
        self.warm, self.shake = False, None
        self.steady, self.fix, self.keep = Steady(num_envs), np.ones(num_envs, bool), np.ones(num_envs, bool)

    def _pose(self, obj, xyz):
        p = torch.zeros(self.n, 7, device=self.dev)
        p[:, :3] = torch.as_tensor(np.asarray(xyz), dtype=torch.float32, device=self.dev) + self.origins
        p[:, 6] = 1.0
        self.scene[obj].write_root_pose_to_sim_index(root_pose=p)
        self.scene[obj].write_root_velocity_to_sim_index(root_velocity=torch.zeros(self.n, 6, device=self.dev))

    def reset(self, layouts, q0, start=None):
        """layouts: one {cubes, bins} per copy. q0: (copies, joints) starting joint angles. start: (copies, 3) x, y, yaw of every robot."""
        for c in COLOURS:
            self._pose(f"cube_{c}", [l["cubes"][c] for l in layouts])
            self._pose(f"bin_{c}", [l["bins"][c] for l in layouts])
        s = torch.as_tensor(np.zeros((self.n, 3)) if start is None else np.asarray(start), dtype=torch.float32, device=self.dev)
        root = torch.zeros(self.n, 7, device=self.dev)
        root[:, :2], root[:, 2] = s[:, :2], 0.76
        root[:, 5], root[:, 6] = torch.sin(s[:, 2] / 2), torch.cos(s[:, 2] / 2)
        root[:, :3] += self.origins
        self.robot.write_root_pose_to_sim_index(root_pose=root)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(self.n, 6, device=self.dev))
        q = self.default.clone()
        q[:, self.ids] = torch.as_tensor(q0, dtype=torch.float32, device=self.dev)
        self.robot.write_joint_position_to_sim_index(position=q)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        self.hold, self.last, self.count = q, torch.zeros(self.n, len(self.legs), device=self.dev), 0
        self.command = torch.zeros(self.n, 4, device=self.dev)                    # forward, left, turn (m/s, rad/s), hip height (m)
        self.command[:, 3] = HIP_HEIGHT
        self.steady.reset()
        self.scene.reset()
        self.scene.update(self.dt)
        if not self.warm:                                                         # the first reset after start-up leaves some copies with leftover forces
            self.warm = True
            for _ in range(20):
                self.step(q0)
            self.reset(layouts, q0, start)

    @torch.inference_mode()
    def _balance(self):
        d = self.robot.data
        see = torch.cat([self.command, d.root_lin_vel_b.torch, d.root_ang_vel_b.torch, d.projected_gravity_b.torch,
                         (d.joint_pos.torch - self.default)[:, self.seen], 0.1 * d.joint_vel.torch[:, self.seen], self.last], 1)
        self.last = self.policy(see).clone()
        self.hold[:, self.legs] = self.last * 0.25 + self.default[:, self.legs]

    def step(self, q_target, render=False):
        """One physics step toward (copies, joints) target angles; the walking policy answers on every fourth."""
        self.hold[:, self.ids] = torch.as_tensor(q_target, dtype=torch.float32, device=self.dev)
        if self.count % POLICY_EVERY == 0:
            self._balance()
        self.count += 1
        self.robot.actuators.target_command.set_position_index(value=self.hold)
        self.scene.write_data_to_sim()
        self.sim.step(render=render)
        self.scene.update(self.dt)

    def walk_to(self, goal=(PLACE_X, 0.0, 0.0), speed=0.45, turn=0.6):
        """Steer toward (x, y, yaw). Call it on every policy step while walking; at the goal the policy just balances. -> distance, angle left"""
        p = self.pose()
        dx, dy, yaw = goal[0] + STOP_SHORT - p[:, 0], goal[1] - p[:, 1], p[:, 3]
        dyaw = (goal[2] - yaw + np.pi) % (2 * np.pi) - np.pi
        v = np.column_stack([np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy]) * 1.2
        v[:, 0], v[:, 1] = np.clip(v[:, 0], -speed / 2, speed), np.clip(v[:, 1], -speed / 2, speed / 2)
        self.command[:, :3] = torch.as_tensor(np.column_stack([v, np.clip(1.5 * dyaw, -turn, turn)]), dtype=torch.float32, device=self.dev)
        return np.hypot(dx - STOP_SHORT, dy), np.abs(dyaw)

    def pose(self):
        """(copies, 4): x, y, height, yaw of the pelvis."""
        d = self.robot.data
        x, y, z, w = d.root_quat_w.torch.unbind(-1)
        return torch.cat([d.root_pos_w.torch - self.origins, torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))[:, None]], 1).cpu().numpy()

    def follow(self, q_plan, render=False):
        """One physics step along a plan: the arms make up for the body's sway, and the robot steps back if it drifts from its place."""
        if self.count % POLICY_EVERY == 0:
            d = self.robot.data
            x, y, z, w = d.root_quat_w.torch.cpu().numpy().T
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]).transpose(2, 0, 1)
            p = (d.root_pos_w.torch - self.origins).cpu().numpy()
            self.now = self.steady(q_plan, p, R, self.fix)
            yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
            p = p - [PLACE_X, 0, 0]
            v = np.column_stack([-np.cos(yaw) * p[:, 0] - np.sin(yaw) * p[:, 1], np.sin(yaw) * p[:, 0] - np.cos(yaw) * p[:, 1], -yaw])
            least, slack = np.array([0.13, 0.13, 0.2]), np.array([0.02, 0.02, 0.05])               # the policy ignores slower commands; inside the slack it stands
            v = np.where(np.abs(v) > slack, np.sign(v) * np.clip(np.abs(v) * [2.0, 2.0, 4.0], least, [0.3, 0.3, 0.8]), 0) * self.keep[:, None]
            self.command[:, :3] = torch.as_tensor(v, dtype=torch.float32, device=self.dev)
        self.step(self.now, render)

    def start(self, plans):
        self.plans, self.t, self.ends = plans, np.zeros(len(plans)), np.array([x.duration for x in plans])
        self.q_plan = np.stack([x(0) for x in plans])

    def play(self, render=False):
        """One physics step of the plans given to start(). Every copy has its own clock: it slows down while a hand is off its place, until body and arm have caught up."""
        if self.count % POLICY_EVERY == 0:
            rate = np.clip((0.045 - self.steady.miss.max(1)) / 0.03, 0.25, 1.0)
            rate = np.where(self.fix, rate, 1.0)
            self.t = self.t + rate * POLICY_EVERY * self.dt
            self.q_plan = np.stack([x(t) for x, t in zip(self.plans, self.t)])
        self.follow(self.q_plan if self.shake is None else self.q_plan + self.shake(self.t), render)

    def playing(self):
        return self.t < self.ends

    def walk_in(self, q_wait, seconds=9.0, each=None):
        """Walks from wherever it was put to its place at the table, arms in the waiting pose, and settles. each(): called after every 1/50 s."""
        for k in range(int(seconds * PHYSICS_HZ)):
            if k % POLICY_EVERY == 0:
                self.walk_to()
                if each and k:
                    each()
            self.step(q_wait, render=bool(each) and k % POLICY_EVERY == POLICY_EVERY - 1)

    def as_planned(self):
        """Measured joints without the sway correction: what they would be if the body stood still in its place. This is what GR00T sees and answers in."""
        q = self.joints().astype(float)
        for k, a in enumerate(self.steady.arms):
            q[:, a.ids[3:]] -= self.steady.d[:, k]
        return q

    def joints(self):
        return self.robot.data.joint_pos.torch[:, self.ids].cpu().numpy()

    def legs_now(self):
        return self.robot.data.joint_pos.torch[:, self.leg_ids].cpu().numpy()

    def cubes(self):
        """(copies, 3 colours, xyz) in the robot frame."""
        return torch.stack([self.scene[f"cube_{c}"].data.root_pos_w.torch - self.origins for c in COLOURS], 1).cpu().numpy()


@configclass
class CameraSceneCfg(SortSceneCfg):
    """Adds the one sensor the policy gets: a colour camera in the G1's head, where the real robot has its own tilted 44 degrees down; wide enough to see every cube of every layout."""
    ego = CameraCfg(prim_path="{ENV_REGEX_NS}/Robot/torso_link/head_link/ego", update_period=0.0, height=256, width=256, data_types=["rgb"],
                    renderer_cfg=IsaacRtxRendererCfg(), spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955, clipping_range=(0.05, 5.0)),
                    offset=CameraCfg.OffsetCfg(pos=(0.04485, 0.0, 0.35325), rot=(0.6509, -0.6509, 0.27629, -0.27629), convention="ros"))


@configclass
class ShowSceneCfg(CameraSceneCfg):
    """Adds a camera beside the table, for people to watch."""
    side = CameraCfg(prim_path="{ENV_REGEX_NS}/side", update_period=0.0, height=480, width=640, data_types=["rgb"], renderer_cfg=IsaacRtxRendererCfg(),
                     spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)),
                     offset=CameraCfg.OffsetCfg(pos=(1.55, 1.15, 1.75), rot=(0.37283, 0.78166, -0.45129, -0.21526), convention="ros"))


def change_look(ws, seeds):
    """Changed-appearance scenes: new table colour and cube shades in every copy, new light for the whole group. Layout and physics stay the same.
    Everything follows from the seeds, so all brains see identical scenes. Returns what was changed."""
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdShade
    stage = omni.usd.get_context().get_stage()

    def paint(path, rgb):
        n = 0
        for p in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
            if p.IsA(UsdShade.Shader) and p.GetAttribute("inputs:diffuseColor"):
                p.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(*map(float, rgb)))
                n += 1
        if not n:
            raise RuntimeError(f"nothing to paint at {path}")

    group = np.random.default_rng(seeds[0])
    light = dict(intensity=round(float(group.choice([600.0, 900.0, 2000.0, 2600.0])), 0), color=[round(float(v), 2) for v in group.uniform((0.75, 0.75, 0.7), 1.0)])
    lamp = stage.GetPrimAtPath("/World/light")
    lamp.GetAttribute("inputs:intensity").Set(light["intensity"])
    lamp.GetAttribute("inputs:color").Set(Gf.Vec3f(*light["color"]))
    out = []
    for i, s in enumerate(seeds):
        rng = np.random.default_rng(s)
        table = rng.uniform(0.1, 0.8) + rng.uniform(-0.08, 0.08, 3)
        shade = {c: np.clip(np.array(RGB[c]) * rng.uniform(0.7, 1.25) + rng.uniform(0, 0.06, 3), 0, 1) for c in COLOURS}
        paint(f"/World/envs/env_{i}/table", table)
        for c in COLOURS:
            paint(f"/World/envs/env_{i}/cube_{c}", shade[c])
        out.append(dict(light=light, table=table.round(2).tolist(), cubes={c: v.round(2).tolist() for c, v in shade.items()}))
    return out
