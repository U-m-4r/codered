"""The referee's rules, on made-up cube paths.  Laptop environment:  python tests/test_scoring.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from scoring import REST, Referee
from layout import TABLE_TOP

BINS = dict(red=[0.5, 0.2, TABLE_TOP], green=[0.5, 0.0, TABLE_TOP], blue=[0.5, -0.2, TABLE_TOP])
START = np.array([[0.3, 0.2, REST], [0.3, 0.0, REST], [0.3, -0.2, REST]])
IN = REST + 0.004


def play(steps):
    r, xyz, t = Referee(BINS, START, 1.0), START.copy(), 0.0
    for cube, pos, secs in steps:
        for _ in range(int(secs * 20)):
            t += 0.05
            if cube is not None:
                xyz[cube] = pos
            r.see(t, xyz)
    return r.result()


up = lambda x, y: [x, y, REST + 0.1]
put = lambda i, y: [(i, up(0.3, START[i, 1]), .2), (i, up(0.5, y), .2), (i, [0.5, y, IN], .2)]
good = play(put(0, 0.2) + put(1, 0.0) + put(2, -0.2) + [(None, None, 2)])
assert good["success"] and good["correct"] == 3 and good["lifted"] == 3 and good["drops"] == good["wrong_bin"] == 0 and 1.6 < good["time_s"] < 2.0, good
swapped = play(put(0, 0.0) + put(1, 0.2) + put(2, -0.2) + [(None, None, 2)])
assert not swapped["success"] and swapped["correct"] == 1 and swapped["wrong_bin"] == 2 and swapped["drops"] == 0, swapped
again = play([(0, up(0.3, 0.2), .2), (0, [0.4, 0.2, REST], .2)] + put(0, 0.2) + [(None, None, 2)])
assert again["drops"] == 1 and again["retries"] == 1 and again["correct"] == 1 and not again["success"], again
short = play(put(0, 0.2) + put(1, 0.0) + put(2, -0.2) + [(None, None, 0.5)])
assert not short["success"] and short["correct"] == 3, short                      # must rest for the full second
held = play(put(0, 0.2) + put(1, 0.0) + [(2, up(0.5, -0.2), 3)])
assert not held["success"] and held["correct"] == 2, held                         # held above the bin does not count
tilted = play(put(0, 0.2) + put(1, 0.0) + [(2, up(0.5, -0.2), .2), (2, [0.5, -0.2, TABLE_TOP + 0.051], 2)])
assert tilted["success"] and tilted["correct"] == 3, tilted                        # lies tilted on the bin's floor: counts
rim = play(put(0, 0.2) + put(1, 0.0) + [(2, up(0.5, -0.2), .2), (2, [0.5, -0.2, TABLE_TOP + 0.053], 2)])
assert not rim["success"] and rim["correct"] == 2, rim                             # too high to touch the floor: does not count
gone = play([(1, [0.3, 0.9, 0.0], 1)])
assert gone["off_table"] == 1 and gone["correct"] == 0 and gone["lifted"] == 0, gone
idle = play([(None, None, 2)])
assert idle["touched"] == idle["lifted"] == idle["correct"] == 0
print("referee: all rules ok")
