"""One set of joint ranges for B and C.  GR00T environment; run once after dataset/to_lerobot.py.

GR00T scales every joint by its range in the training data. If each brain had its own ranges, B and C would differ in more than where their
motions came from. So the ranges are taken from both datasets together, with NVIDIA's own functions, and the same files go into both.
"""
import json
from pathlib import Path

from g1_profile import PROFILE, TAG
import numpy as np
from gr00t.data.stats import LE_ROBOT_DATA_FILENAME, RelativeActionLoader, calculate_dataset_statistics
from gr00t.data.types import ActionRepresentation
from gr00t.data.utils import to_json_serializable

DATA = Path(__file__).resolve().parent.parent / "data/lerobot"
SETS = [DATA / "human", DATA / "control"]


def main():
    info = json.loads((SETS[0] / "meta/info.json").read_text())["features"]
    absolute = calculate_dataset_statistics([f for s in SETS for f in s.glob(LE_ROBOT_DATA_FILENAME)], [k for k, v in info.items() if "float" in v["dtype"]])
    relative = {}
    for key, c in zip(PROFILE["action"].modality_keys, PROFILE["action"].action_configs):
        if c.rep == ActionRepresentation.RELATIVE:
            x = []
            for s in SETS:
                load = RelativeActionLoader(s, TAG, key)
                x += [m for i in range(len(load)) for m in load.load_relative_actions(i)]
            x = np.stack(x)
            relative[key] = dict(max=x.max(0), min=x.min(0), q01=np.quantile(x, 0.01, axis=0), q99=np.quantile(x, 0.99, axis=0), mean=x.mean(0), std=x.std(0))
    for s in SETS:
        (s / "meta/stats.json").write_text(json.dumps(absolute, indent=1))
        (s / "meta/relative_stats.json").write_text(json.dumps(to_json_serializable(relative), indent=1))
    print("[ranges] written for", ", ".join(s.name for s in SETS))


if __name__ == "__main__":
    for s in SETS:                                             # NVIDIA's loader wants the files to exist
        for f in ("stats.json", "relative_stats.json"):
            if not (s / "meta" / f).exists():
                (s / "meta" / f).write_text("{}")
    main()
