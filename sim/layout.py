"""Layouts and joint trajectories from data/waypoints. Plain numpy, no simulator needed."""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "data/waypoints"
COLOURS = ("red", "green", "blue")
CUBE, BIN_OUT, BIN_WALL, BIN_H = 0.055, 0.105, 0.004, 0.050
TABLE_TOP, TABLE_EDGE = 0.80, 0.15                      # same as configs/retarget.yaml
HIGHEST_REST = BIN_WALL + CUBE * 3 ** 0.5 / 2      # 5.16 cm: a cube standing on one corner on the bin's floor. Anything higher is held or lies on the rim.

WAIST = [f"waist_{a}_joint" for a in ("yaw", "roll", "pitch")]
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
HAND = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
JOINTS = (WAIST + [f"{s}_{a}_joint" for s in ("left", "right") for a in ARM]                     # the 31 joints our plans and GR00T move;
          + [f"{s}_hand_{h}_joint" for s in ("left", "right") for h in HAND])                    # the 12 leg joints belong to the walking policy
PARTS = dict(waist=slice(0, 3), left_arm=slice(3, 10), right_arm=slice(10, 17), left_hand=slice(17, 24), right_hand=slice(24, 31))
PHYSICS_HZ, FPS, HIP_HEIGHT, PELVIS_Z = 200, 20, 0.72, 0.735


def load(kind, accepted_only=True):
    out = [json.loads(f.read_text()) for f in sorted((W / kind if (W / kind).exists() else Path(kind)).glob("*.json"))]
    return [d for d in out if not accepted_only or d.get("qa", {"accepted": True})["accepted"]]


def in_bin(cube_xyz, bin_xyz):
    """Cube centre inside the bin's inner walls, and low enough to touch the floor of the bin, flat or tilted."""
    lim = BIN_OUT / 2 - BIN_WALL
    d = np.asarray(cube_xyz) - np.asarray(bin_xyz)
    return (np.abs(d[..., 0]) < lim) & (np.abs(d[..., 1]) < lim) & (d[..., 2] < HIGHEST_REST) & (d[..., 2] > 0)


def arrivals(names):
    """Where the robot starts walking: somewhere 1.1 to 1.6 m before the table, a little to the side, a little turned. Fixed by the scene's name."""
    import zlib
    return np.array([np.random.default_rng(zlib.crc32(n.encode())).uniform([-1.6, -0.25, -0.3], [-1.1, 0.25, 0.3]) for n in names])


class Trajectory:
    """Joint targets over time, straight from a waypoint file."""

    def __init__(self, d, grips=None):
        grips = grips or d["hand_joints"]
        q = {**{n: 0.0 for n in JOINTS}, **d["home_joints"]}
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
        self.smooth = PchipInterpolator(self.t, self.q, axis=0)          # no sudden changes of speed, which would push the balancing body around

    def __call__(self, t):
        return self.smooth(np.clip(t, 0, self.duration))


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


# ---- GR00T N1.6's own G1 format: 43 joint positions in, 35 numbers out ----
STATE_PARTS = dict(left_leg=(0, 6), right_leg=(6, 12), waist=(12, 15), left_arm=(15, 22), right_arm=(22, 29), left_hand=(29, 36), right_hand=(36, 43))
ACTION_PARTS = dict(left_arm=(0, 7), right_arm=(7, 14), left_hand=(14, 21), right_hand=(21, 28), waist=(28, 31), base_height_command=(31, 32), navigate_command=(32, 35))
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
LEG_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right") for j in LEG]


def to_state(legs, q):
    return np.concatenate([legs, q], -1)


def to_action(q):
    """The walking policy keeps the robot in its place while it sorts, so the walking command is 0 and the hip height constant."""
    q = np.asarray(q)
    return np.concatenate([q[..., 3:], q[..., :3], np.full(q.shape[:-1] + (1,), HIP_HEIGHT), np.zeros(q.shape[:-1] + (3,))], -1)


def from_action(v):
    v = np.asarray(v)
    return np.concatenate([v[..., 28:31], v[..., :28]], -1)
