"""More examples from the same videos: every training clip's plan again, with its cubes moved a little.  -> data/shifted_plans/

  python retarget/shifted_plans.py && python retarget/plan_to_waypoints.py shifted
  python retarget/shifted_plans.py wide && python retarget/plan_to_waypoints.py wide      third try: moved up to 7.5 cm -> data/wide_plans/
Per training clip: the plan as filmed (_s00) and COUNT copies in which every cube is moved by up to SHIFT_CM. Bin places, pick order, timing and the
shape of the carry path stay the human's; the path is bent so that it starts at the moved cube. Only clips marked "train" are read for making plans.
A copy is refused if two cubes get too close, a cube leaves the area our cubes were filmed in, or it resembles a test or tuning scene.
"""
import json
import shutil
import sys
import numpy as np
from random_plans import C, COL, hi, like_test, lo, train
from real2sim import ROOT, to_robot

SEED, COUNT, SHIFT_CM, NEAR_M = 20261230, 10, (3.0, 4.0), 0.05        # 3 and 4 table cm are both about 2.5 cm in front of the robot
OUT, FIRST = ROOT / "data/shifted_plans", 0
if sys.argv[1:] == ["wide"]:
    SEED, SHIFT_CM, OUT, FIRST = 20261231, (9.0, 12.0), ROOT / "data/wide_plans", 11
SCENES = json.loads((ROOT / "data/eval_layouts.json").read_text())
SCENES["tuning"] = SCENES["tuning"] + json.loads((ROOT / "data/practice_layouts.json").read_text())["tuning"] * (FIRST > 0)


def like_scene(cubes, bins):
    """Same bin order as a test or tuning scene and every cube within NEAR_M of it, measured on the robot's table."""
    mine, xy = sorted(COL, key=lambda c: bins[c][0]), {c: to_robot(*cubes[c])[:2] for c in COL}
    return any(mine == sorted(COL, key=lambda c: s["bins"][c][1]) and max(np.linalg.norm(xy[c] - s["cubes"][c][:2]) for c in COL) < NEAR_M
               for g in ("test", "tuning") for s in SCENES[g])


def moved(plan, rng):
    while True:
        d = {c: rng.uniform(-1, 1, 2) * SHIFT_CM for c in COL}
        cubes = {c: (np.array(plan["initial_cubes"][c]) + d[c]).round(2).tolist() for c in COL}
        xy = np.array([cubes[c] for c in COL])
        if (xy < lo).any() or (xy > hi).any() or min(np.linalg.norm(xy[i] - xy[j]) for i, j in ((0, 1), (0, 2), (1, 2))) < C["min_cube_distance_cm"]:
            continue
        if like_test(cubes, plan["bins"]) or like_scene(cubes, plan["bins"]):
            continue
        picks = []
        for k in plan["picks"]:
            p = np.array(k["path_xyh_cm"], float)
            p[:, :2] += np.linspace(1, 0, len(p))[:, None] * d[k["cube"]]
            picks.append({**k, "path_xyh_cm": p.round(2).tolist()})
        return dict(initial_cubes=cubes, picks=picks)


if __name__ == "__main__":
    assert all(p["split"] == "train" for p in train)
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    for n, p in enumerate(train):
        for k in range(FIRST, FIRST + COUNT + (not FIRST)):
            q = {**p, **(moved(p, np.random.default_rng([SEED, n, k])) if k else {}), "clip_id": f"{p['clip_id']}_s{k:02d}", "made_from": p["clip_id"]}
            (OUT / f"{q['clip_id']}.json").write_text(json.dumps(q))
    print(f"{len(train)} training clips -> {len(list(OUT.glob('*.json')))} plans")
