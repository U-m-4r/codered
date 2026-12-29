"""24 practice scenes -> data/practice_layouts.json, for choosing settings of brain B's second try. Never reported as a result.

Random scenes like the ones in make_layouts.py, from another seed. Refused if they look like a test scene, a tuning scene or a filmed layout.
"""
import json
from multiprocessing import Pool
import numpy as np
from make_layouts import COL, ROOT, candidates, solve

SEED, COUNT, NEAR_M = 20261231, 24, 0.05


def near(a, b):
    left = lambda s: sorted(COL, key=lambda c: s["bins"][c][1])
    return left(a) == left(b) and max(np.linalg.norm(np.subtract(a["cubes"][c][:2], b["cubes"][c][:2])) for c in COL) < NEAR_M


if __name__ == "__main__":
    fixed = json.loads((ROOT / "data/eval_layouts.json").read_text())
    with Pool(6) as pool:
        good = [d for d in pool.map(solve, candidates(np.random.default_rng(SEED))[0], 1) if d["qa"]["accepted"]]
    good = [d for d in good if not any(near(d, s) for g in ("test", "tuning") for s in fixed[g])][:COUNT]
    assert len(good) == COUNT, len(good)
    scenes = [dict(id=f"practice_{i + 1:02d}", source="random", clip=None, seed=3000 + i, cubes=d["cubes"], bins=d["bins"]) for i, d in enumerate(good)]
    (ROOT / "data/practice_layouts.json").write_text(json.dumps(dict(made_with=dict(seed=SEED), test=[], tuning=scenes), indent=1))
    print(len(scenes), "practice scenes")
