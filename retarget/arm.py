"""Arm kinematics for the simulated humanoid: forward kinematics and IK with joint limits, from the robot's own joint tree.

configs/robot_<name>.json is dumped from the robot's USD file. Robot frame: origin on the floor under the pelvis,
x forward, y left, z up, metres. This is the planning-time reach check; Isaac's controller executes the motion later.
"""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parent.parent


def T(p, q_wxyz):
    m = np.eye(4)
    m[:3, :3] = Rot.from_quat(np.roll(q_wxyz, -1)).as_matrix()
    m[:3, 3] = p
    return m


class Robot:
    def __init__(self, name, base_height):
        self.name = name
        d = json.loads((ROOT / f"configs/robot_{name}.json").read_text())
        self.joints, self.by_child = {}, {}
        for j in d["joints"]:
            if not j["child"] or not j["parent"]:
                continue
            j["A"], j["B"] = T(j["p0"], j["r0"]), np.linalg.inv(T(j["p1"], j["r1"]))
            j["moves"] = "axis" in j
            if j["moves"]:
                j["ax"] = np.eye(3)["XYZ".index(j["axis"])]
                j["lim"] = np.radians([j["lo"], j["hi"]])
            self.joints[j["name"]] = j
            self.by_child[j["child"]] = j
        self.bodies = {k: T(*v) for k, v in d["bodies"].items()}
        self.base = np.eye(4)
        self.base[2, 3] = base_height

    @lru_cache(None)
    def chain(self, link, root="base_link"):
        out = []
        while link != root:
            j = self.by_child[link]
            out.append(j)
            link = j["parent"]
        return out[::-1]

    def fk(self, link, q, frames=False):
        """Pose of `link` in the robot frame; q = {joint: rad}. With frames=True also each joint's origin and axis."""
        m, fr = self.base.copy(), {}
        for j in self.chain(link):
            m = m @ j["A"]
            if j["moves"]:
                fr[j["name"]] = (m[:3, 3].copy(), m[:3, :3] @ j["ax"])
                r = np.eye(4)
                r[:3, :3] = Rot.from_rotvec(j["ax"] * q.get(j["name"], 0.0)).as_matrix()
                m = m @ r
            m = m @ j["B"]
        return (m, fr) if frames else m


TIP = {"index": 0.040, "middle": 0.047, "thumb": 0.033}      # fingertip distance beyond its last joint (from the mesh)


class Hand:
    """Precision grip between thumb and index+middle fingertips."""

    def __init__(self, robot, side):
        self.r, self.side, self.S = robot, side, side[0].upper()
        self.link = f"{side}_hand_pitch_link"
        self.home = np.linalg.inv(robot.fk(self.link, {}))
        s = self.S
        self.names = [f"{s}_index_proximal_joint", f"{s}_index_intermediate_joint", f"{s}_thumb_proximal_yaw_joint",
                      f"{s}_thumb_proximal_pitch_joint", f"{s}_thumb_distal_joint"]
        self.lim = np.array([robot.joints[n]["lim"] for n in self.names])

    def tips(self, v):
        q = dict(zip(self.names, v))
        q[f"{self.S}_middle_proximal_joint"], q[f"{self.S}_middle_intermediate_joint"] = v[0], v[1]
        f = lambda l, d: (self.home @ self.r.fk(f"{self.S}_{l}_link", q) @ np.array([d, 0, 0, 1]))[:3]
        return (f("index_intermediate", TIP["index"]) + f("middle_intermediate", TIP["middle"])) / 2, f("thumb_distal", TIP["thumb"])

    def points(self, v):
        """Points on the surface of the palm, fingers and thumb in the hand link's frame, for clearance checks."""
        s, q = self.S, dict(zip(self.names, v))
        for f in ("middle", "ring", "pinky"):
            q[f"{s}_{f}_proximal_joint"], q[f"{s}_{f}_intermediate_joint"] = v[0], v[1]
        out = []
        for l, (a, b) in json.loads((ROOT / f"configs/hand_bounds_{self.r.name}.json").read_text()).items():
            if l == self.link or (l.startswith(s + "_") and l in self.r.by_child):
                n = 4 if l == self.link else 3
                g = np.array(np.meshgrid(*[np.linspace(a[i], b[i], n if i == int(np.argmax(np.subtract(b, a))) else 2) for i in range(3)])).reshape(3, -1)
                m = self.home @ self.r.fk(l, q)
                out.append((m[:3, :3] @ g).T + m[:3, 3])
        return np.vstack(out)

    def solve_grip(self, width, centre_weight=0.0):
        """Finger joints that put the fingertips `width` apart, as far from the palm as possible.
        centre_weight pulls the grip from the thumb side toward the middle of the palm.
        -> joints, grip centre and grip axis (fingers -> thumb) in the hand link's frame."""
        from scipy.optimize import minimize
        best = None
        for seed in range(12):
            v0 = self.lim[:, 0] + np.random.default_rng(seed).random(5) * (self.lim[:, 1] - self.lim[:, 0])

            def cost(v):
                a, b = self.tips(v)
                n = b - a
                return 400 * (np.linalg.norm(n) - width) ** 2 * 10 + 60 * n[2] ** 2 + 2 * (a[2] + b[2]) + centre_weight * abs(a[0] + b[0])   # -z is toward the fingertips
            s = minimize(cost, v0, bounds=self.lim, method="L-BFGS-B")
            if best is None or s.fun < best.fun:
                best = s
        a, b = self.tips(best.x)
        return dict(zip(self.names, best.x.round(4).tolist())), (a + b) / 2, (b - a) / np.linalg.norm(b - a)


class Arm:
    """IK for one arm. The waist and legs stay still (the standing controller owns them)."""

    def __init__(self, robot, side, grip_centre, grip_axis, hand_points=None, floor=None):
        self.r, self.side, self.link = robot, side, f"{side}_hand_pitch_link"
        self.names = [j["name"] for j in robot.chain(self.link) if j["moves"] and j["name"].startswith(side)]
        lim = np.array([robot.joints[n]["lim"] for n in self.names])
        m = np.radians(3)                                     # stay off the hard limits
        self.lo, self.hi = lim[:, 0] + m, lim[:, 1] - m
        self.c, self.n = np.append(grip_centre, 1.0), np.asarray(grip_axis)
        self.hand = None if hand_points is None else np.c_[hand_points, np.ones(len(hand_points))]
        self.floor = floor                                    # no part of the hand may go below this height
        self.rest = np.array([-np.pi / 2 if "elbow" in n else 0.0 for n in self.names])

    def pose(self, v):
        m = self.r.fk(self.link, dict(zip(self.names, v)))
        return (m @ self.c)[:3], m[:3, :3] @ self.n, -m[:3, 2], m          # grip centre, grip axis, finger direction, link pose

    def lowest(self, v):
        return float((self.pose(v)[3] @ self.hand.T)[2].min())

    def inside(self, v, box):
        """How deep the hand reaches into a box (0 = clear)."""
        p = (self.pose(v)[3] @ self.hand.T)[:3].T
        return float(np.clip((np.asarray(box[1]) - np.abs(p - box[0])).min(1), 0, None).max())

    def ik(self, target, max_tilt_deg, start=None, align=False, floor=None, obstacles=(), only_start=False):
        """Put the grip centre on `target` with a level grip and fingers within max_tilt of straight down.
        align=True also lines the grip up with the cube's faces (cubes stand square to the table).
        floor: the hand must stay above this height. obstacles: (centre, half size) boxes the hand must not enter.
        -> joints, position error (m), tilt (deg), grip-axis slope (deg)."""
        from scipy.optimize import least_squares
        ct, floor = np.cos(np.radians(max_tilt_deg)), self.floor if floor is None else floor

        def res(v):
            p, n, d, m = self.pose(v)
            low = 0.0 if self.hand is None else max(0.0, floor - (m[2] @ self.hand.T).min())
            return np.r_[low * 100, [self.inside(v, o) * 100 for o in obstacles], (p - target) * 100, n[2] * 4, 4 * n[0] * n[1] if align else 0.0, max(0.0, ct - (-d[2])) * 12, (v - (self.rest if start is None else start)) * 0.02]
        best = None
        seeds = [start] if start is not None else []
        seeds += [] if only_start else [self.rest, self.rest * 1.1 + np.array([-.4, (-.3 if self.side == "right" else .3), 0, 0, 0, 0, 0]),
                  np.array([-.6, (-.5 if self.side == "right" else .5), 0, -1.2, 1.3 if self.side == "right" else -1.3, 0, 0]),
                  np.array([-.6, (-.5 if self.side == "right" else .5), 0, -1.2, -1.3 if self.side == "right" else 1.3, 0, 0])]
        for s0 in seeds:
            s = least_squares(res, np.clip(s0, self.lo + 1e-4, self.hi - 1e-4), bounds=(self.lo, self.hi), max_nfev=40)
            if best is None or s.cost < best.cost:
                best = s
            p, n, d, _ = self.pose(best.x)
            clear = self.hand is None or (self.lowest(best.x) > floor - 0.002 and all(self.inside(best.x, o) < 0.002 for o in obstacles))
            if clear and np.linalg.norm(p - target) < 0.004 and abs(n[2]) < 0.1 and -d[2] > ct - 0.02:
                break
        p, n, d, _ = self.pose(best.x)
        return best.x, float(np.linalg.norm(p - target)), float(np.degrees(np.arccos(np.clip(-d[2], -1, 1)))), float(np.degrees(np.arcsin(abs(np.clip(n[2], -1, 1)))))
