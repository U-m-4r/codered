"""The fixed test scenes -> data/eval_layouts.json.  Laptop environment; run once, before any training result exists.

test    30 scenes: 4 from our held-out clips (layouts 11 and 12) + 26 new random ones. Used once per brain, for the score.
tuning   6 scenes: for choosing settings. Never reported.
A random scene is refused if it looks like any training scene of B or C (same bin order and every cube within 8 cm), or if the
arm could not sort it even with perfect knowledge. The scripted solutions go to tests/out/eval_plans, only to check in the simulator
that every scene can be done (sim\\run.ps1 replay.py --kind E:\\codered\\tests\\out\\eval_plans). No brain ever sees them.
"""
import json
import shutil
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "retarget"))
import plan_to_waypoints as P
import random_plans as R
from real2sim import to_robot

SEED, N_RANDOM, N_TUNING, NEAR_CM, TRIED = 20261213, 26, 6, 8.0, 80
COL = R.COL
OUT = ROOT / "tests/out/eval_plans"


def order(bins):
    return sorted(COL, key=lambda c: bins[c][0])


def alike(a, b):
    return order(a["bins"]) == order(b["bins"]) and max(np.linalg.norm(np.subtract(a["initial_cubes"][c], b["initial_cubes"][c])) for c in COL) < NEAR_CM


def solve(plan):
    cubes = {c: to_robot(*v, P.HALF).round(4).tolist() for c, v in plan["initial_cubes"].items()}
    bins = {c: to_robot(*v).round(4).tolist() for c, v in plan["bins"].items()}
    w = P.waypoints(plan)
    bad = P.check(w, cubes)
    A = P.arms()
    return dict(source_id=plan["clip_id"], layout_id=plan["layout_id"], split="test", cubes=cubes, bins=bins, waypoints=w, qa=dict(accepted=not bad, problems=bad),
                hand_joints={s: a.grip_joints for s, a in A.items()}, home_joints={n: float(v) for a in A.values() for n, v in zip(a.names, a.home)})


def candidates(rng):
    used = R.train + R.test + [json.loads(f.read_text()) for f in sorted((ROOT / "data/control_plans").glob("*.json"))]
    out, near = [], 0
    while len(out) < TRIED:
        xy = rng.uniform(R.lo, R.hi, (3, 2))
        if min(np.linalg.norm(xy[i] - xy[j]) for i, j in ((0, 1), (0, 2), (1, 2))) < R.C["min_cube_distance_cm"]:
            continue
        p = dict(initial_cubes={c: xy[i].round(2).tolist() for i, c in enumerate(COL)}, bins={c: R.slots[i].round(2).tolist() for c, i in zip(COL, rng.permutation(3))})
        if any(alike(p, u) for u in used + out):
            near += 1
            continue
        picks, t = [], 0.0
        for o, i in enumerate(rng.permutation(3)):
            ph = {}
            for k, d in R.dur.items():
                ph[k], t = [t, t + d], t + d
            c = COL[i]
            picks.append(dict(order=o + 1, cube=c, goal_bin=c, phases_s=ph, path_xyh_cm=[[*q, 0.0] for q in np.linspace(p["initial_cubes"][c], p["bins"][c], 12).tolist()]))
        out.append({**p, "clip_id": f"x{len(out):03d}", "layout_id": "", "picks": picks})
    return out, near


if __name__ == "__main__":
    cand, near = candidates(np.random.default_rng(SEED))
    with Pool(6) as pool:
        own, rnd = pool.map(solve, R.test, 1), pool.map(solve, cand, 1)
    good = [d for d in rnd if d["qa"]["accepted"]]
    if len(good) < N_RANDOM + N_TUNING:
        raise SystemExit(f"only {len(good)} usable scenes out of {TRIED}")
    sets = dict(test=own + good[:N_RANDOM], tuning=good[N_RANDOM:N_RANDOM + N_TUNING])
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    scenes = {}
    for name, ds in sets.items():
        scenes[name] = []
        for i, d in enumerate(ds):
            src = "our clip" if d in own else "random"
            id_ = f"{name}_{i + 1:02d}"
            scenes[name].append(dict(id=id_, source=src, clip=d["source_id"] if src == "our clip" else None, seed=1000 * (name == "tuning") + i + 1, cubes=d["cubes"], bins=d["bins"]))
            (OUT / f"{id_}.json").write_text(json.dumps({**d, "source_id": id_}))
    last = cand.index(next(c for c in cand if c["clip_id"] == sets["tuning"][-1]["source_id"])) + 1
    why = Counter(d["qa"]["problems"][0].split(": ")[-1].split(" by")[0] for d in rnd[:last] if not d["qa"]["accepted"])
    (ROOT / "data/eval_layouts.json").write_text(json.dumps(dict(made_with=dict(seed=SEED, too_close_to_training=near, not_doable_by_the_arm=sum(why.values())), **scenes), indent=1))
    print({k: len(v) for k, v in scenes.items()}, "| refused: too close to training", near, "| not doable", dict(why), "| own clips solvable", [d["qa"]["accepted"] for d in own])
    print("bin orders", Counter("".join(c[0] for c in sorted(COL, key=lambda c: -s["bins"][c][1])) for s in scenes["test"]))
