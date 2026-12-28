"""Arm kinematics for the simulated humanoid: forward kinematics and IK with joint limits, from the robot's own joint tree.

configs/robot_<name>.json is dumped from the robot's USD file. Robot frame: origin on the floor under the pelvis when it stands at the table,
x forward, y left, z up, metres. This is the planning-time reach check; Isaac's controller executes the motion later.
"""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parent.parent
WAIST = ("waist_yaw_joint", "waist_pitch_joint")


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
    def chain(self, link, root="pelvis"):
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


class Hand:
    """The G1's three-finger hand: index and middle finger side by side, thumb opposite, seven motors.
    A grip uses four numbers: finger knuckle, finger tip, thumb knuckle, thumb tip (positive = closing). Shapes come from the robot's own USD."""

    def __init__(self, robot, side):
        d = json.loads((ROOT / f"configs/hand_{robot.name}.json").read_text())
        self.r, self.side, self.link, self.s = robot, side, f"{side}_wrist_yaw_link", 1 if side == "left" else -1
        self.home = np.linalg.inv(robot.fk(self.link, {}))
        self.hulls = {k: np.array(v) for k, v in d["hulls"].items() if k.startswith(side)}

    def joints(self, g):
        f0, f1, t1, t2 = g
        q = {f"{f}_{i}": -v for f in ("index", "middle") for i, v in ((0, f0), (1, f1))}
        q.update(thumb_0=0.0, thumb_1=t1, thumb_2=t2)
        return {f"{self.side}_hand_{k}_joint": round(float(v) * self.s, 4) + 0.0 for k, v in q.items()}

    def points(self, q, only=""):
        out = []
        for l, v in self.hulls.items():
            if only in l:
                m = np.eye(4) if l == self.link else self.home @ self.r.fk(l, q)
                out.append((m[:3, :3] @ v.T).T + m[:3, 3])
        return np.vstack(out)


class Arm:
    """IK for one arm plus the waist's turn and lean; the walking policy owns the legs. The waist is used only as far as the arm needs it.
    The grip is given in the hand link's frame: its centre, its axis (fingers to thumb) and which way is down."""

    def __init__(self, robot, side, grip_centre, grip_axis, grip_down, hand_points=None, floor=None, inward_deg=None, waist=((-0.001, 0.001), (0.0, 0.26))):
        self.r, self.side, self.link = robot, side, f"{side}_wrist_yaw_link"
        chain = robot.chain(self.link)
        self.names = [j["name"] for j in chain if j["moves"] and (j["name"].startswith(side) or j["name"] in WAIST)]
        lim = np.array([robot.joints[n]["lim"] for n in self.names])
        m = np.radians(3)                                     # stay off the hard limits
        self.lo, self.hi = lim[:, 0] + m, lim[:, 1] - m
        self.w = np.array([0.02] * len(self.names))           # pull toward the previous posture; the waist is pulled to upright
        for n, (lo, hi) in zip(WAIST, waist):
            i = self.names.index(n)
            self.lo[i], self.hi[i], self.w[i] = lo, hi, 0.25
        self.upright = np.array([n in WAIST for n in self.names])
        if inward_deg is not None:                            # the torso is in the way of the upper arm
            i = self.names.index(f"{side}_shoulder_roll_joint")
            if side == "left":
                self.lo[i] = -np.radians(inward_deg)
            else:
                self.hi[i] = np.radians(inward_deg)
        self.c, self.n, self.d = np.append(grip_centre, 1.0), np.asarray(grip_axis), np.asarray(grip_down)
        self.hand = None if hand_points is None else np.c_[hand_points, np.ones(len(hand_points))]
        self.floor = floor                                    # no part of the hand may go below this height
        s = 1 if side == "left" else -1
        self.rest = np.array([{"shoulder_roll": 0.2 * s, "elbow": 0.3, "wrist_roll": -1.4 * s}.get(n.split("_", 1)[1][:-6], 0.0) for n in self.names])
        self.pre, self.K, acc = [], [], robot.base.copy()     # constant part before each joint; joint axis as a cross-product matrix
        for j in chain:
            acc = acc @ j["A"]
            if j["name"] in self.names:
                x, y, z = j["ax"]
                self.pre.append(acc)
                self.K.append(np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]))
                acc = np.eye(4)
            acc = acc @ j["B"]
        self.post = acc

    def links(self, V):
        """Hand link pose for a batch of joint vectors (k, 7) -> (k, 4, 4)."""
        V = np.atleast_2d(V)
        m = np.broadcast_to(np.eye(4), (len(V), 4, 4))
        for i, (A, K) in enumerate(zip(self.pre, self.K)):
            s, c = np.sin(V[:, i])[:, None, None], np.cos(V[:, i])[:, None, None]
            r = np.zeros((len(V), 4, 4))
            r[:, :3, :3] = np.eye(3) + s * K + (1 - c) * (K @ K)
            r[:, 3, 3] = 1
            m = m @ A @ r
        return m @ self.post

    def pose(self, v):
        m = self.links(v)[0]
        return (m @ self.c)[:3], m[:3, :3] @ self.n, m[:3, :3] @ self.d, m          # grip centre, grip axis, grip's own "down", link pose

    def lowest(self, v):
        return float((self.pose(v)[3][2] @ self.hand.T).min())

    @staticmethod
    def _inside(p, box):
        return np.clip((np.asarray(box[1]) - np.abs(p - np.asarray(box[0]))).min(-1), 0, None).max(-1)

    def inside(self, v, box):
        """How deep the hand reaches into a box (0 = clear)."""
        return float(self._inside((self.pose(v)[3] @ self.hand.T)[:3].T, box))

    def ik(self, target, max_tilt_deg, start=None, align=False, floor=None, obstacles=(), only_start=False):
        """Put the grip centre on `target` with a level grip, leaning at most max_tilt from the grip's designed angle.
        align=True also lines the grip up with the cube's faces (cubes stand square to the table).
        floor: the hand must stay above this height. obstacles: (centre, half size) boxes the hand must not enter.
        -> joints, position error (m), tilt (deg), grip-axis slope (deg)."""
        from scipy.optimize import least_squares
        ct, floor = np.cos(np.radians(max_tilt_deg)), self.floor if floor is None else floor
        ref = np.where(self.upright, 0.0, self.rest if start is None else start)

        def many(V):
            m = self.links(V)
            p, n, d = (m @ self.c)[:, :3], m[:, :3, :3] @ self.n, m[:, :3, :3] @ self.d
            out = [(p - target) * 100, n[:, 2:3] * 4, (4 * n[:, 0] * n[:, 1] if align else 0 * p[:, 0])[:, None],
                   np.maximum(0, ct + d[:, 2:3]) * 12, (V - ref) * self.w]
            if self.hand is not None:
                h = np.swapaxes(m[:, :3] @ self.hand.T, 1, 2)
                out += [np.maximum(0, floor - h[:, :, 2].min(1))[:, None] * 100] + [self._inside(h, o)[:, None] * 100 for o in obstacles]
            return np.concatenate(out, 1)

        def jac(v):
            E = np.vstack([v, v + np.eye(len(v)) * 1e-6])
            r = many(E)
            return ((r[1:] - r[0]) / 1e-6).T
        best = None
        seeds = [start] if start is not None else []
        seeds += [] if only_start else [self.rest]
        for s0 in seeds:
            s = least_squares(lambda v: many(v[None])[0], np.clip(s0, self.lo + 1e-4, self.hi - 1e-4), jac, bounds=(self.lo, self.hi), max_nfev=40)
            if best is None or s.cost < best.cost:
                best = s
        p, n, d, _ = self.pose(best.x)
        return best.x, float(np.linalg.norm(p - target)), float(np.degrees(np.arccos(np.clip(-d[2], -1, 1)))), float(np.degrees(np.arcsin(abs(np.clip(n[2], -1, 1)))))
