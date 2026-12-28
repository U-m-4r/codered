"""Are cubes sorted into the right kind of ending?  Laptop environment:  python tests/test_failures.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from failures import ending
from layout import TABLE_TOP as T

S = dict(cubes=dict(red=[.3, .2, T + .0275], green=[.3, 0, T + .0275], blue=[.3, -.2, T + .0275]), bins=dict(red=[.5, .2, T], green=[.5, 0, T], blue=[.5, -.2, T]))
for xyz, want in (([.5, .2, T + .031], "right"), ([.5, .2, T + .051], "right"), ([.5, 0, T + .031], "wrong"), ([.5, .12, T + .063], "high"), ([.4, .1, T + .2], "high"),
                  ([.3, .2, T + .0275], "start"), ([.36, .2, T + .0275], "table"), ([.3, .2, .03], "table")):
    assert ending(xyz, "red", S) == want, (xyz, want, ending(xyz, "red", S))
print("failure analysis: all endings ok")
