"""Keep the grips from find_grip.py that each arm can really use at our cube and bin positions -> tests/out/grip_shortlist.json"""
import json, sys
from multiprocessing import Pool
import numpy as np
from arm import Arm, Hand, Robot, ROOT
from real2sim import TABLE_Z, to_robot
H, TILT = 0.0275, 12
_r = Robot("gr1t2", 0.93)


def make(side, g, squeeze=0.0):
    h = Hand(_r, side)
    q = [h.joints(g["f_open"], g["yaw"], g["p_open"]), h.joints(g["f_touch"], g["yaw"], g["p_touch"])]
    return Arm(_r, side, g["centre"], g["axis"], g["down"], np.vstack([h.points(x) for x in q]), TABLE_Z)


def targets():
    out = dict(left=[], right=[])
    for f in sorted((ROOT / "data/extracted").glob("L*.json")) + sorted((ROOT / "data/control_plans").glob("*.json"))[:40]:
        p = json.loads(f.read_text())
        for k in p["picks"]:
            c, b = to_robot(*p["initial_cubes"][k["cube"]]), to_robot(*p["bins"][k["goal_bin"]])
            y = b[1] if abs(b[1]) > 0.10 else c[1]
            out["left" if y > 0 else "right"].append((c, b))
    rng = np.random.default_rng(0)
    return {s: [v[i] for i in rng.choice(len(v), 14, replace=False)] for s, v in out.items()}


def reach(job):
    side, g, T = job
    a, rng, ok, tables = make(side, g), np.random.default_rng(0), [], []
    starts = [a.rest] + [np.clip(a.rest + rng.normal(0, 0.9, 7), a.lo, a.hi) for _ in range(9)]
    for c, b in T:
        good = False
        for s0 in starts:
            q, e, t, sl = a.ik(np.r_[c[:2], TABLE_Z + H], TILT, s0, align=True, floor=TABLE_Z + 0.004, only_start=True)
            if e > 0.004 or sl > 8 or t > TILT + 2 or a.lowest(q) < TABLE_Z + 0.002: continue
            bad, q1 = 0, q
            for tgt, fl, al in ((np.r_[c[:2], TABLE_Z + H + 0.14], 0.058, False), (np.r_[(c[:2] + b[:2]) / 2, TABLE_Z + H + 0.14], 0.058, False), (np.r_[b[:2], TABLE_Z + H + 0.14], 0.058, False), (np.r_[b[:2], TABLE_Z + H + 0.08], 0.055, False)):
                q2, e, t, sl = a.ik(tgt, TILT, q1, floor=TABLE_Z + fl, only_start=True)
                bad += e > 0.006 or t > TILT + 8 or np.abs(q2 - q1).max() > 1.8; q1 = q2
            if not bad: good = True; break
        ok.append(good)
    return float(np.mean(ok))


if __name__ == "__main__":
    G, T, jobs = json.loads((ROOT / "tests/out/grips.json").read_text()), targets(), []
    for side in ("left", "right"):
        keep = []
        for g in G[side]:                                     # best first, skipping near copies
            v = np.r_[g["axis"], g["down"]]
            if g["score"] > 1.7 and all(np.abs(v - np.r_[k["axis"], k["down"]]).max() > 0.22 for k in keep): keep.append(g)
            if len(keep) == 60: break
        jobs += [(side, g, T[side]) for g in keep]
    print(len(jobs), "grips to check", flush=True)
    with Pool(8) as p: r = p.map(reach, jobs, chunksize=1)
    out = {s: sorted([dict(g, reach=round(x, 2)) for (ss, g, _), x in zip(jobs, r) if ss == s], key=lambda g: (-g["reach"], -g["score"])) for s in ("left", "right")}
    (ROOT / "tests/out/grip_shortlist.json").write_text(json.dumps(out, indent=1))
    for s in out:
        print(s); [print("  ", {k: g[k] for k in ("reach", "score", "tilt", "axis", "down", "yaw", "gaps_mm", "clear_mm")}) for g in out[s][:10]]
