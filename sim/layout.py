"""Layouts and joint trajectories from data/waypoints. Plain numpy, no simulator needed."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "data/waypoints"
COLOURS = ("red", "green", "blue")
CUBE, BIN_OUT, BIN_WALL, BIN_H = 0.055, 0.105, 0.004, 0.050
TABLE_TOP = 0.994
HIGHEST_REST = BIN_WALL + CUBE * 3 ** 0.5 / 2      # 5.16 cm: a cube standing on one corner on the bin's floor. Anything higher is held or lies on the rim.

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "wrist_yaw", "wrist_roll", "wrist_pitch")
FINGERS = ("index", "middle", "ring", "pinky")
JOINTS = ([f"left_{a}_joint" for a in ARM] + [f"right_{a}_joint" for a in ARM]
          + [f"{s}_{f}_{p}_joint" for s in "LR" for f in FINGERS for p in ("proximal", "intermediate")]
          + [f"{s}_thumb_{p}_joint" for s in "LR" for p in ("proximal_yaw", "proximal_pitch", "distal")])
# Waiting pose: hands raised beside the cubes, clear of the other arm and of the camera's view of the table.
HOME = {"shoulder_pitch": 0.6, "shoulder_roll": 1.5, "elbow_pitch": -1.8}      # same as configs/retarget.yaml


def load(kind, accepted_only=True):
    out = [json.loads(f.read_text()) for f in sorted((W / kind if (W / kind).exists() else Path(kind)).glob("*.json"))]
    return [d for d in out if not accepted_only or d.get("qa", {"accepted": True})["accepted"]]


def home_arm(side):
    s = 1 if side == "left" else -1
    return {f"{side}_{a}_joint": HOME.get(a, 0.0) * (s if a == "shoulder_roll" else 1) for a in ARM}


def in_bin(cube_xyz, bin_xyz):
    """Cube centre inside the bin's inner walls, and low enough to touch the floor of the bin, flat or tilted."""
    lim = BIN_OUT / 2 - BIN_WALL
    d = np.asarray(cube_xyz) - np.asarray(bin_xyz)
    return (np.abs(d[..., 0]) < lim) & (np.abs(d[..., 1]) < lim) & (d[..., 2] < HIGHEST_REST) & (d[..., 2] > 0)


class Trajectory:
    """Joint targets over time, straight from a waypoint file."""

    def __init__(self, d, grips=None):
        grips = grips or d["hand_joints"]
        q = dict(d.get("home_joints") or {**home_arm("left"), **home_arm("right")})
        for s in ("left", "right"):
            q.update(grips[s]["open"])
        keys, self.events = [(0.0, dict(q)), (0.5, dict(q))], []
        for w in d["waypoints"]:
            q.update(w["joints"])
            q.update(grips[w["arm"]][w["hand"]])
            keys.append((max(w["t"], 0.51), dict(q)))
            self.events.append((w["t"], w["pick"], w["cube"], w["name"], w["arm"]))
        keys.append((keys[-1][0] + 0.7, dict(q)))              # let the last cube settle
        self.t = np.array([k[0] for k in keys])
        self.q = np.array([[k[1][n] for n in JOINTS] for k in keys])
        self.duration = float(self.t[-1])

    def __call__(self, t):
        i = int(np.clip(np.searchsorted(self.t, t, "right") - 1, 0, len(self.t) - 2))
        s = np.clip((t - self.t[i]) / max(self.t[i + 1] - self.t[i], 1e-6), 0, 1)
        return self.q[i] + s * (self.q[i + 1] - self.q[i])


def write_bin_usd(colour, rgb):
    """Open box with five walls, as one kinematic body."""
    o, w, h = BIN_OUT, BIN_WALL, BIN_H
    parts = {"floor": ((0, 0, w / 2), (o, o, w)), "x0": ((-(o - w) / 2, 0, h / 2), (w, o, h)), "x1": (((o - w) / 2, 0, h / 2), (w, o, h)),
             "y0": ((0, -(o - w) / 2, h / 2), (o, w, h)), "y1": ((0, (o - w) / 2, h / 2), (o, w, h))}
    s = '#usda 1.0\n(\n    defaultPrim = "bin"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\ndef Xform "bin" (\n    prepend apiSchemas = ["PhysicsRigidBodyAPI"]\n)\n{\n    bool physics:kinematicEnabled = 1\n'
    for n, (p, size) in parts.items():
        s += (f'    def Cube "{n}" (\n        prepend apiSchemas = ["PhysicsCollisionAPI"]\n    )\n    {{\n        double size = 1\n'
              f'        float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]\n        color3f[] primvars:displayColor = [{tuple(rgb)}]\n'
              f'        double3 xformOp:translate = {p}\n        float3 xformOp:scale = {size}\n        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]\n    }}\n')
    f = ROOT / f"sim/assets/bin_{colour}.usda"
    f.write_text(s + "}\n")
    return f.as_posix()


# ---- GR00T's GR1 format (robot_sim demo data: 26 numbers, 20 frames/s, fingers positive when closed) ----
GR1_FPS = 20
GR1_PARTS = dict(left_arm=(0, 7), right_arm=(7, 14), left_hand=(14, 20), right_hand=(20, 26))


def to_gr1(q):
    """(.., all 36 joints) -> (.., 26): left arm 7, right arm 7, left hand 6, right hand 6 (four fingers, thumb pitch, thumb yaw)."""
    q = np.asarray(q)
    j = JOINTS.index
    hand = lambda S: [-q[..., j(f"{S}_{f}_proximal_joint")] for f in ("pinky", "ring", "middle", "index")] + [q[..., j(f"{S}_thumb_proximal_pitch_joint")], -q[..., j(f"{S}_thumb_proximal_yaw_joint")]]
    return np.concatenate([q[..., :14], np.stack(hand("L") + hand("R"), -1)], -1)


FINGERTIP = {"index": 1.128, "middle": 1.131, "ring": 1.143, "pinky": 1.129}      # linked fingertip = ratio * knuckle (robot USD)


def from_gr1(v):
    """The inverse of to_gr1; linked joints follow their motors."""
    v = np.asarray(v)
    out = np.zeros(v.shape[:-1] + (len(JOINTS),))
    out[..., :14] = v[..., :14]
    for S, o in (("L", 14), ("R", 20)):
        for k, f in enumerate(("pinky", "ring", "middle", "index")):
            out[..., JOINTS.index(f"{S}_{f}_proximal_joint")] = -v[..., o + k]
            out[..., JOINTS.index(f"{S}_{f}_intermediate_joint")] = -v[..., o + k] * FINGERTIP[f]
        out[..., JOINTS.index(f"{S}_thumb_proximal_pitch_joint")] = v[..., o + 4]
        out[..., JOINTS.index(f"{S}_thumb_distal_joint")] = v[..., o + 4] * 0.974
        out[..., JOINTS.index(f"{S}_thumb_proximal_yaw_joint")] = -v[..., o + 5]
    return out
