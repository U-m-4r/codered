"""Arm motions for the grip tournament: each shortlisted grip picks cubes at two places and drops them in a bin.
Writes tests/out/grip_trials.json for sim/grip_tournament.py."""
import json
from multiprocessing import Pool
import numpy as np
from arm import Hand, ROOT
from pick_grips import H, TILT, _r, make, targets
from real2sim import TABLE_Z
SQUEEZE = 0.35


def plan(job):
    side, g, (c, b), k = job
    a, rng, h = make(side, g), np.random.default_rng(0), Hand(_r, side)
    Z = lambda p, z: np.r_[p[:2], TABLE_Z + H + z]
    best = None
    for s0 in [a.rest] + [np.clip(a.rest + rng.normal(0, 0.9, 7), a.lo, a.hi) for _ in range(15)]:
        q, e, t, sl = a.ik(Z(c, 0), TILT, s0, align=True, floor=TABLE_Z + 0.004, only_start=True)
        if e > 0.004 or sl > 8 or a.lowest(q) < TABLE_Z + 0.002: continue
        q0, e0, *_ = a.ik(Z(c, 0.10), TILT, q, align=True, floor=TABLE_Z + 0.058, only_start=True)
        seq, last, err, step = [], q, e0, np.abs(q0 - q).max()
        for tgt in (Z(c, 0.14), Z((c + b) / 2, 0.14), Z(b, 0.14), Z(b, 0.08)):
            last2, e2, *_ = a.ik(tgt, TILT, last, floor=TABLE_Z + 0.055, only_start=True)
            err, step, last = max(err, e2), max(step, np.abs(last2 - last).max()), last2
            seq.append(last2)
        if best is None or err * 100 + step < best[0]: best = (err * 100 + step, q0, q, seq, err)
    if best is None or best[4] > 0.008: return None
    _, q0, q, (lift, mid, over, low), _ = best
    steps = [("pre_grasp", 1.5, q0, "open"), ("grasp", 1.2, q, "open"), ("close", 0.7, q, "closed"), ("lift", 1.2, lift, "closed"), ("carry", 1.0, mid, "closed"),
             ("carry", 1.0, over, "closed"), ("lower", 0.7, low, "closed"), ("release", 0.6, low, "open"), ("retreat", 0.7, over, "open")]
    t, w = 0, []
    for n, dt, qq, hh in steps:
        t += dt; w.append(dict(pick=1, cube="red", arm=side, name=n, t=t, hand=hh, joints=dict(zip(a.names, qq.round(4).tolist()))))
    grips = {side: dict(open=h.joints(g["f_open"], g["yaw"], g["p_open"]), closed=h.joints(g["f_touch"] - SQUEEZE, g["yaw"], g["p_touch"] + SQUEEZE))}
    return dict(side=side, grip=k, cube=[*c[:2].round(4).tolist(), TABLE_Z + H], bin=[*b[:2].round(4).tolist(), TABLE_Z], waypoints=w, grips=grips)


if __name__ == "__main__":
    G, T = json.loads((ROOT / "tests/out/grip_shortlist.json").read_text()), targets()
    jobs = [(s, g, T[s][j], k) for s in ("left", "right") for k, g in enumerate(G[s]) if g["reach"] >= 0.75 for j in (0, 5, 9)]
    with Pool(8) as p: r = [x for x in p.map(plan, jobs, chunksize=1) if x]
    (ROOT / "tests/out/grip_trials.json").write_text(json.dumps(r))
    print(len(jobs), "jobs", len(r), "planned; grips", {s: len({x["grip"] for x in r if x["side"] == s}) for s in ("left", "right")})
