"""Shared config, colours and paths for the vision code."""
import re
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "configs/camera_table.yaml").read_text(encoding="utf8"))
SPLIT = yaml.safe_load((ROOT / "configs/split.yaml").read_text(encoding="utf8"))
CALIB_FILE = ROOT / "configs/camera_calibration.json"
RAW, OUT = ROOT / "data/raw_videos", ROOT / "data/extracted"
TRACKS, DEBUG = OUT / "tracks", OUT / "debug_videos"

COLOURS = CFG["cube"]["colours"]
BGR = {"red": (40, 40, 230), "green": (40, 200, 40), "blue": (230, 150, 30)}
CUBE = CFG["cube"]["edge_cm"]
BIN_W, BIN_D, BIN_H = (CFG["bins"][k] for k in ("width_cm", "depth_cm", "height_cm"))
SCALE = 0.5  # detection runs at half resolution (960x540)


def all_clips():
    """Every clip in the dataset, without the excluded ones (even if their videos are copied back in)."""
    return [p.stem for p in sorted(RAW.glob("L*_clip_*.mp4")) if int(p.stem[-2:]) not in SPLIT["excluded_clips"]]


def clip_info(path):
    """L03_clip_12.mp4 -> clip_id, layout, number and train/test split."""
    m = re.fullmatch(r"(L\d+)_clip_(\d+)", Path(path).stem)
    if not m:
        raise ValueError(f"unexpected clip name: {path}")
    n = int(m[2])
    return {"clip_id": Path(path).stem, "layout_id": m[1], "clip_number": n,
            "split": "test" if n in SPLIT["test_clips"] else "train"}
