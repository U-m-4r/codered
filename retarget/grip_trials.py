"""Which grip works best on whole tasks? Plans the same video layouts with several shortlisted grips -> tests/out/grip_plans/<grip>__<layout>.json,
which sim/replay.py then acts out. Prints how many layouts each grip can reach."""
import json
import shutil
from multiprocessing import Pool
import numpy as np
import plan_to_waypoints as P
from real2sim import ROOT

OUT = ROOT / "tests/out/grip_plans"
mirror = lambda g: dict(g, centre=[g["centre"][0], -g["centre"][1], 0.0], axis=[g["axis"][0], -g["axis"][1], 0.0], down=[g["down"][0], -g["down"][1], 0.0])


def shortlist(n=8):
    keep = []
    for g in json.loads((ROOT / "tests/out/grips.json").read_text())["left"]:
        v = np.r_[np.array(g["touch"]) / 2, g["hand_tilt"] / 20]
        if all(np.abs(v - np.r_[np.array(k["touch"]) / 2, k["hand_tilt"] / 20]).max() > 0.2 for k in keep) and sum(k["hand_tilt"] == g["hand_tilt"] for k in keep) < 3:
            keep.append(g)
        if len(keep) == n:
            break
    return keep


def one(job):
    i, g, f = job
    P.arms(dict(left=g, right=mirror(g)))
    plan = json.loads(f.read_text())
    w = P.waypoints(plan)
    cubes = {c: P.to_robot(*v, P.HALF).round(4).tolist() for c, v in plan["initial_cubes"].items()}
    bad = P.check(w, cubes)
    d = dict(source_id=f"g{i}__{plan['layout_id']}", waypoints=w, cubes=cubes, bins={c: P.bin_to_robot(*v).round(4).tolist() for c, v in plan["bins"].items()}, qa=dict(accepted=not bad, problems=bad),
             hand_joints={s: a.grip_joints for s, a in P.arms().items()}, home_joints={n: round(float(v), 4) for a in P.arms().values() for n, v in zip(a.names, a.home)})
    (OUT / f"{d['source_id']}.json").write_text(json.dumps(d))
    return i, plan["layout_id"], bad


if __name__ == "__main__":
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    G = shortlist()
    (ROOT / "tests/out/grip_shortlist.json").write_text(json.dumps(G, indent=1))
    F = [f for f in sorted((ROOT / "data/extracted").glob("L*.json")) if json.loads(f.read_text())["split"] == "train"][::8]
    with Pool(8) as p:
        r = p.map(one, [(i, g, f) for f in F for i, g in enumerate(G)], chunksize=1)
    for i, g in enumerate(G):
        mine = [x for x in r if x[0] == i]
        print(i, {k: g[k] for k in ("hand_tilt", "centre", "open", "touch", "length_mm")}, f"reachable {sum(not x[2] for x in mine)}/{len(mine)}", [x[2][0] for x in mine if x[2]][:2])
