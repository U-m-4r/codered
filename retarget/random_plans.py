"""Brain C's plans: same file format as the vision code, but no human information.

Random cube spots, random bin order, random pick order, straight-line carry. Bins stand in the same three places and
phases last as long as in our videos (medians), so the only difference from brain B is where the plan came from.
"""
import json
import numpy as np
from real2sim import CFG, ROOT

C, COL = CFG["random_plans"], ["red", "green", "blue"]
plans = [json.loads(f.read_text()) for f in sorted((ROOT / "data/extracted").glob("L*_clip_*.json"))]
train = [p for p in plans if p["split"] == "train"]
test = [p for p in plans if p["split"] == "test"]
spots = np.array([p["initial_cubes"][c] for p in train for c in COL])
lo, hi = spots.min(0), spots.max(0)                                     # same area our cubes were placed in
slots = np.mean([sorted(p["bins"].values()) for p in train], 0)
dur = {n: float(np.median([b - a for p in train for k in p["picks"] for q, (a, b) in k["phases_s"].items() if q == n]))
       for n in ("approach", "grasp", "lift", "transfer", "release")}


def like_test(cubes, bins):
    order = sorted(COL, key=lambda c: bins[c][0])
    return any(order == t["bin_order_left_to_right"] and max(np.linalg.norm(np.subtract(cubes[c], t["initial_cubes"][c])) for c in COL) < 8 for t in test)


if __name__ == "__main__":
    rng = np.random.default_rng(C["seed"])
    out = ROOT / "data/control_plans"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("rand_*.json"):
        f.unlink()
    n = 0
    while n < C["count"]:
        xy = rng.uniform(lo, hi, (3, 2))
        if min(np.linalg.norm(xy[i] - xy[j]) for i, j in ((0, 1), (0, 2), (1, 2))) < C["min_cube_distance_cm"]:
            continue
        cubes = {c: xy[i].round(2).tolist() for i, c in enumerate(COL)}
        bins = {c: slots[i].round(2).tolist() for c, i in zip(COL, rng.permutation(3))}
        if like_test(cubes, bins):
            continue
        n += 1
        picks, t = [], 0.0
        for o, i in enumerate(rng.permutation(3)):
            c, ph = COL[i], {}
            for k, d in dur.items():
                ph[k], t = [round(t, 3), round(t + d, 3)], t + d
            line = np.linspace(cubes[c], bins[c], 12)
            picks.append(dict(order=o + 1, cube=c, goal_bin=c, phases_s=ph, path_xyh_cm=[[*q.round(2).tolist(), 0.0] for q in line]))
        name = f"rand_{n:03d}"
        (out / f"{name}.json").write_text(json.dumps(dict(
            clip_id=name, layout_id=name, split="train", source_video=None, seed=C["seed"], initial_cubes=cubes, bins=bins,
            bin_order_left_to_right=sorted(COL, key=lambda c: bins[c][0]), picks=picks, qa=dict(accepted=True)), indent=1))
    print(n, "random plans; cube area", lo.round(1), hi.round(1), "bin slots", slots.round(1).tolist(), "durations", {k: round(v, 2) for k, v in dur.items()})
