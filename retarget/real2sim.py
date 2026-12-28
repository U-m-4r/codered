"""Table centimetres -> robot-frame metres. All numbers come from configs/retarget.yaml."""
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "configs/retarget.yaml").read_text(encoding="utf8"))
_t, TABLE_Z = CFG["transform"], CFG["robot"]["table_top_m"]


def to_robot(x_cm, y_cm, height_m=0.0):
    return np.array([_t["forward_offset_m"] + _t["depth_scale"] * y_cm / 100,
                     _t["width_scale"] * (x_cm - _t["centre_x_cm"]) / 100, TABLE_Z + height_m])


def bin_to_robot(x_cm, y_cm, height_m=0.0):
    """Bins stand a little closer to the robot than the scaled video says, so that its short arms can reach over them."""
    return to_robot(x_cm, y_cm, height_m) - np.array([_t["bins_closer_m"], 0.0, 0.0])


def matrix():
    """4x4 from (table x cm, table y cm, height m, 1) to the robot frame, for the records."""
    o = to_robot(0, 0)
    return np.column_stack([to_robot(1, 0) - o, to_robot(0, 1) - o, [0, 0, 1], o]).tolist() + [[0, 0, 0, 1]]
