"""Does the data check notice broken demos?  Laptop environment:  python tests/test_qa_checks.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dataset"))
from qa_checks import check_demo, scene_gap

N = 200


def demo(shift=2):
    """Smooth made-up movement whose commands run `shift` frames ahead of the joints."""
    x = np.sin(np.arange(N + 40)[:, None] / 15 + np.arange(29))
    x[:, 26:] = 0
    return pd.DataFrame({"observation.state": list(x[20:20 + N]), "action": list(x[20 + shift:20 + shift + N]), "timestamp": np.arange(N) / 20, "next.done": np.arange(N) == N - 1})


def broken(change):
    t = demo()
    change(t)
    return check_demo(t, N, N)[0]


def nan(t):
    t.at[50, "action"] = np.r_[np.nan, np.zeros(28)]


def short(t):
    t.at[50, "observation.state"] = np.zeros(25)


assert check_demo(demo(), N, N) == ([], 2)
assert check_demo(demo(), N - 1, N)[0] == ["length"]                   # a video frame is missing
assert check_demo(demo(-3), N, N)[0] == ["aligned"]                    # commands paired with later pictures
assert broken(lambda t: t.__setitem__("timestamp", np.r_[np.arange(N - 1), 3] / 20)) == ["time"]
assert broken(lambda t: t.__setitem__("next.done", False)) == ["ends"]
assert broken(nan) == ["finite"]
assert broken(short) == ["shape"]
a = dict(cubes=dict(red=[.3, .1, 1], green=[.3, 0, 1], blue=[.3, -.1, 1]), bins=dict(red=[.5, .2, 1], green=[.5, 0, 1], blue=[.5, -.2, 1]))
b = {**a, "cubes": {**a["cubes"], "red": [.3, .15, 1]}}
assert scene_gap(a, a) == 0 and abs(scene_gap(a, b) - .05) < 1e-9
assert scene_gap(a, {**a, "bins": dict(red=[.5, 0, 1], green=[.5, .2, 1], blue=[.5, -.2, 1])}) == np.inf
print("data checks: every kind of damage is noticed")
