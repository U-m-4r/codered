"""The simulated workspace: GR1T2 at a table with three cubes and three bins, many copies side by side.

World axes equal the robot frame of the waypoint files (x forward, y left, z up) inside every copy.
Import only after the simulator has been launched.
"""
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import CameraCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.utils import configclass, replace
from isaaclab_assets.robots.fourier import GR1T2_HIGH_PD_CFG
from isaaclab_physx.renderers import IsaacRtxRendererCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg
from layout import COLOURS, CUBE, HOME, JOINTS, TABLE_TOP, write_bin_usd

RGB = dict(red=(0.80, 0.05, 0.05), green=(0.05, 0.55, 0.10), blue=(0.05, 0.15, 0.75))
PHYSICS_HZ = 120
CUBE_KG, FRICTION = 0.08, 1.0

# The USD's finger drives allow 2000 N m; a real hand of this size manages roughly 15 N at the fingertip.
FINGERS = dict(stiffness=20.0, damping=1.0, joint_effort_limit=1.5)
_HANDS = {f"{s}-hand": ImplicitActuatorCfg(joint_names_expr=[f"{s[0].upper()}_.*_proximal_joint", f"{s[0].upper()}_thumb_proximal_.*"], **FINGERS) for s in ("left", "right")}
_HANDS["linked-fingertips"] = ImplicitActuatorCfg(joint_names_expr=["[LR]_.*_intermediate_joint", "[LR]_thumb_distal_joint"], stiffness=0.0, damping=0.0)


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
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1400.0, color=(0.9, 0.9, 0.9)))
    table = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/table", init_state=AssetBaseCfg.InitialStateCfg(pos=(0.569, 0.0, TABLE_TOP - 0.02)),
                         spawn=sim_utils.CuboidCfg(size=(0.80, 1.40, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                                                   visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.47, 0.38), roughness=0.8)))
    robot: ArticulationCfg = replace(
        GR1T2_HIGH_PD_CFG, prim_path="{ENV_REGEX_NS}/Robot",
        actuators={**{k: v for k, v in GR1T2_HIGH_PD_CFG.actuators.items() if "hand" not in k}, **_HANDS},
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.93), joint_vel={".*": 0.0},
            joint_pos={"(head|waist)_.*": 0.0, ".*_(hip|knee|ankle)_.*": 0.0, "[LR]_.*": 0.0, ".*_shoulder_yaw_joint": 0.0, ".*_wrist_.*": 0.0,
                       ".*_shoulder_pitch_joint": HOME["shoulder_pitch"], "left_shoulder_roll_joint": HOME["shoulder_roll"],
                       "right_shoulder_roll_joint": -HOME["shoulder_roll"], ".*_elbow_pitch_joint": HOME["elbow_pitch"]}))
    cube_red, cube_green, cube_blue = (_cube(c) for c in COLOURS)
    bin_red, bin_green, bin_blue = (_bin(c) for c in COLOURS)


class Workspace:
    def __init__(self, sim, num_envs, scene_cfg=SortSceneCfg):
        self.sim = sim
        self.scene = InteractiveScene(scene_cfg(num_envs=num_envs, env_spacing=2.5))
        sim.reset()
        self.n, self.dt, self.dev = num_envs, sim.get_physics_dt(), sim.device
        self.robot = self.scene["robot"]
        self.ids = [self.robot.joint_names.index(j) for j in JOINTS]
        self.origins = self.scene.env_origins

    def _pose(self, obj, xyz):
        p = torch.zeros(self.n, 7, device=self.dev)
        p[:, :3] = torch.as_tensor(np.asarray(xyz), dtype=torch.float32, device=self.dev) + self.origins
        p[:, 6] = 1.0
        self.scene[obj].write_root_pose_to_sim_index(root_pose=p)
        self.scene[obj].write_root_velocity_to_sim_index(root_velocity=torch.zeros(self.n, 6, device=self.dev))

    def reset(self, layouts, q0):
        """layouts: one {cubes, bins} per copy. q0: (copies, joints) starting joint angles."""
        for c in COLOURS:
            self._pose(f"cube_{c}", [l["cubes"][c] for l in layouts])
            self._pose(f"bin_{c}", [l["bins"][c] for l in layouts])
        q = self.robot.data.default_joint_pos.torch.clone()
        q[:, self.ids] = torch.as_tensor(q0, dtype=torch.float32, device=self.dev)
        self.robot.write_joint_position_to_sim_index(position=q)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        self.hold = q
        self.scene.reset()

    def step(self, q_target, render=False):
        """One physics step toward (copies, joints) target angles."""
        self.hold[:, self.ids] = torch.as_tensor(q_target, dtype=torch.float32, device=self.dev)
        self.robot.actuators.target_command.set_position_index(value=self.hold)
        self.scene.write_data_to_sim()
        self.sim.step(render=render)
        self.scene.update(self.dt)

    def joints(self):
        return self.robot.data.joint_pos.torch[:, self.ids].cpu().numpy()

    def cubes(self):
        """(copies, 3 colours, xyz) in the robot frame."""
        return torch.stack([self.scene[f"cube_{c}"].data.root_pos_w.torch - self.origins for c in COLOURS], 1).cpu().numpy()


@configclass
class CameraSceneCfg(SortSceneCfg):
    """Adds the one sensor the policy gets: a colour camera on the robot, in the pose NVIDIA uses for its GR1T2 tasks."""
    ego = CameraCfg(prim_path="{ENV_REGEX_NS}/Robot/base_link/ego", update_period=0.0, height=256, width=256, data_types=["rgb"],
                    renderer_cfg=IsaacRtxRendererCfg(), spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, horizontal_aperture=20.955, clipping_range=(0.05, 5.0)),
                    offset=CameraCfg.OffsetCfg(pos=(0.12, 0.0, 0.74675), rot=(-0.69303, 0.69305, -0.14035, 0.14035), convention="ros"))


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
