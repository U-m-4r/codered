"""Pick the one grip per arm used everywhere: perfect in the simulator tournament, then most of our picks solvable."""
import json, sys
from multiprocessing import Pool
import numpy as np
import plan_to_waypoints as P
ROOT = P.ROOT


HARD = ["L01_clip_04", "L02_clip_06", "L02_clip_10", "L03_clip_11", "L04_clip_16", "L05_clip_22", "L05_clip_24", "L06_clip_26", "L07_clip_32", "L07_clip_33", "L07_clip_35",
        "L08_clip_37", "L08_clip_39", "L09_clip_41", "L10_clip_46", "L11_clip_51", "L11_clip_52", "L12_clip_53", "L12_clip_54"]


def score(job):
    side, k, g = job
    P.arms({side: g}); ok = n = 0
    files = [next((ROOT / "data/extracted").glob(f"{x}.json")) for x in HARD] + sorted((ROOT / "data/control_plans").glob("*.json"))[:12]
    for f in files:
        p = json.loads(f.read_text()); w = P.waypoints(p); cubes = {c: P.to_robot(*v, P.HALF) for c, v in p["initial_cubes"].items()}; moved = set()
        for i in (1, 2, 3):
            ws = [x for x in w if x["pick"] == i]
            if ws[0]["arm"] == side:
                boxes = [(np.array(v), P.HALF + P.L["cube_clearance_m"]) for c, v in cubes.items() if c != ws[0]["cube"] and c not in moved]
                n += 1; ok += not P.solve_pick(ws, boxes)[1]
            moved.add(ws[0]["cube"])
    return side, k, ok, n


if __name__ == "__main__":
    S, R = json.loads((ROOT / "tests/out/grip_shortlist.json").read_text()), json.loads((ROOT / "tests/out/grip_results.json").read_text())
    jobs = [(r[0], r[1], S[r[0]][r[1]]) for r in R if r[5] == 1.0]
    with Pool(8) as p: out = p.map(score, jobs, chunksize=1)
    for o in sorted(out, key=lambda o: (o[0], -o[2])): print(o, "down", S[o[0]][o[1]]["down"], "gaps", S[o[0]][o[1]]["gaps_mm"])
