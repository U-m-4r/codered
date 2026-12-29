"""Is the training data sound?  Laptop environment.

  python dataset/qa_checks.py             -> data/qa_report.md; exit code 1 if anything is wrong
Run it after to_lerobot.py and before training. The simulator is not needed.
"""
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
FPS, N_STATE, N_ACTION = 20, 43, 35
TEST_LAYOUTS = {f"L{n:02d}" for n in yaml.safe_load((ROOT / "configs/split.yaml").read_text(encoding="utf8"))["test_clips"]}      # one clip per layout, same number
VIDEO = "videos/chunk-000/observation.images.ego_view"
SAME_SCENE_M = 0.02          # same bin order and every cube closer than this = the same scene
CHECKS = {
    "length": "Listed length, table rows and video frames agree",
    "time": "Timestamps rise by exactly 1/20 s",
    "shape": "Every row has 43 joint positions and 35 commands; walking command 0, hip height constant",
    "finite": "No missing or infinite numbers",
    "aligned": "Commands lead the measured joints by 0 to 0.5 s, never lag",
    "ends": "Only the last row is marked as the end",
}


def lead(state, action, most=10):
    """By how many frames do commands run ahead of the measured joints? Negative = behind = wrong pairing."""
    def gap(k):
        n = len(state) - abs(k)
        return np.abs(action[max(0, -k):max(0, -k) + n] - state[max(0, k):max(0, k) + n]).mean()
    return min(range(-most, most + 1), key=gap)


def check_demo(t, frames, length):
    """Names of the failed checks, and the lead in frames."""
    bad, k = [], None
    if not len(t) == frames == length:
        bad.append("length")
    if len(t) == 0 or abs(t["timestamp"].iloc[0]) > 1e-6 or not np.allclose(np.diff(t["timestamp"]), 1 / FPS, atol=1e-6):
        bad.append("time")
    done = t["next.done"].to_numpy()
    if len(t) == 0 or done[:-1].any() or not done[-1]:
        bad.append("ends")
    if any(len(x) != n for c, n in (("observation.state", N_STATE), ("action", N_ACTION)) for x in t[c]):
        return bad + ["shape"], k
    s, a = np.stack(t["observation.state"]), np.stack(t["action"])
    if a[:, 32:].any() or np.ptp(a[:, 31]) > 0:
        bad.append("shape")
    if not np.isfinite(s).all() or not np.isfinite(a).all():
        return bad + ["finite"], k
    k = lead(s[:, 15:43], a[:, :28])                  # arms and hands
    if not 0 <= k <= FPS // 2:
        bad.append("aligned")
    return bad, k


def frames_in(f):
    v = cv2.VideoCapture(str(f))
    n = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    v.release()
    return n


def scene_gap(a, b):
    """Distance between two scenes: how far the worst cube is off. Infinite if the bins are in another order."""
    order = lambda s: sorted(s["bins"], key=lambda c: s["bins"][c][1])
    if order(a) != order(b):
        return np.inf
    return max(np.linalg.norm(np.subtract(a["cubes"][c][:2], b["cubes"][c][:2])) for c in a["cubes"])


def main():
    md, wrong, sets, scenes = ["# Training data checks", "", "Made by `dataset/qa_checks.py`.", ""], [], {}, []
    for kind in sys.argv[1:] or ["human"]:
        p = D / "lerobot" / kind
        eps = [json.loads(x) for x in (p / "meta/episodes.jsonl").read_text().splitlines()]

        def one(e):
            i = e["episode_index"]
            t = pd.read_parquet(p / f"data/chunk-000/episode_{i:06d}.parquet")
            motion = hashlib.sha256(np.stack(t["action"]).tobytes()).hexdigest() if all(len(x) == N_ACTION for x in t["action"]) else str(i)
            return (*check_demo(t, frames_in(p / VIDEO / f"episode_{i:06d}.mp4"), e["length"]), motion, t["index"].iloc[0], t["index"].iloc[-1])
        with ThreadPoolExecutor(8) as pool:
            res = list(pool.map(one, eps))
        sets[kind] = dict(eps=eps, res=res)
        for e, r in zip(eps, res):
            wrong += [f"{kind} {e['source_id']}: {CHECKS[b]}" for b in r[0]]
        scenes += [(kind, e["source_id"], json.loads(next(f for f in (D / f"waypoints/{k}/{e['source_id']}.json" for k in (kind, "shifted")) if f.exists()).read_text())) for e in eps]

    md += ["| Check, per demo | " + " | ".join(dict(human="Our videos (B)", control="Random plans (C)", shifted="Our videos, cubes moved a little (B, second try)", wide="Our videos, cubes moved a little or further (B, third try)")[k] for k in sets) + " |", "|---|" + "---|" * len(sets)]
    for c, text in CHECKS.items():
        md.append(f"| {text} | " + " | ".join(f"{sum(c not in r[0] for r in s['res'])}/{len(s['res'])}" for s in sets.values()) + " |")

    every = list(sets.values())
    counts = lambda f: " and ".join(str(f(s)) for s in every)
    test = json.loads((D / "eval_layouts.json").read_text())
    near = {i["id"]: min((scene_gap(i, w), k, s) for k, s, w in scenes) for g in ("test", "tuning") for i in test[g]}
    closest = min(near, key=lambda i: near[i][0])
    index_ok = all(s["res"][0][3] == 0 and all(b[3] == a[4] + 1 for a, b in zip(s["res"], s["res"][1:])) for s in sets.values())
    motions = [r[2] for s in sets.values() for r in s["res"]]
    whole = [("Every set has the same number of demos" if len(every) > 1 else "Number of demos", len({len(s["eps"]) for s in every}) == 1, counts(lambda s: len(s["eps"]))),
             ("Every demo has the same, single instruction", {len(e["tasks"]) for s in sets.values() for e in s["eps"]} == {1} == {len({str(e["tasks"]) for s in sets.values() for e in s["eps"]})}, every[0]["eps"][0]["tasks"][0]),
             ("Row numbers run on without gaps", index_ok, counts(lambda s: s["res"][-1][4] + 1) + " rows"),
             ("No demo appears twice", len(set(motions)) == len(motions), f"{len(set(motions))} different movements"),
             ("No test layout (49 to 60) in the training data", not any(e["layout_id"] in TEST_LAYOUTS or e["source_id"][:3] in TEST_LAYOUTS for s in sets.values() for e in s["eps"]), ""),
             (f"No test scene repeats a training scene (worst cube within {SAME_SCENE_M * 100:.0f} cm)", near[closest][0] > SAME_SCENE_M,
              f"closest: {closest} and {near[closest][2]}, {near[closest][0] * 100:.1f} cm apart")]
    md += ["", "| Check, whole set | Result | Detail |", "|---|---|---|"]
    for text, ok, detail in whole:
        md.append(f"| {text} | {'ok' if ok else 'WRONG'} | {detail} |")
        if not ok:
            wrong.append(f"{text}: {detail}")

    leads = [r[1] for s in sets.values() for r in s["res"] if r[1] is not None]
    if leads:
        md += ["", f"Commands lead the measured joints by {' to '.join(f'{x / FPS:.2f}' for x in sorted({min(leads), max(leads)}))} s."]
    md += ["Layouts: " + counts(lambda s: len({e["layout_id"] for e in s["eps"]})) + ".",
           "What happened to every clip: `data/provenance.csv`.", "", f"**{'Everything is fine.' if not wrong else f'{len(wrong)} problems:'}**"] + [f"- {w}" for w in wrong]
    (D / "qa_report.md").write_text("\n".join(md) + "\n", encoding="utf8", newline="\n")
    print("\n".join(md))
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
