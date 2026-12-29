"""A / B / C side by side -> outputs/eval/report.md and report.json.  Any environment with numpy.

  python eval/report.py [--out outputs/eval]
Counts only. Changes are in percentage points. Uncertainty: scenes are resampled in matched pairs, so each brain is compared on the same scenes.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NAMES = dict(base="A: NVIDIA's model, untrained on this task", human="B: trained on our videos", control="C: trained on random plans",
             shifted="B, second try: more recordings of the same videos", wide="B, third try: trained on, with cubes moved further")


def gain(x, y, per):
    """y - x in percentage points with a 95 % range, resampling the shared scenes."""
    d = (np.array(y, float) - np.array(x, float)) / per * 100
    b = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    return dict(points=round(float(d.mean()), 1), low=round(float(np.percentile(b, 2.5)), 1), high=round(float(np.percentile(b, 97.5)), 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "outputs/eval")
    p.add_argument("--partial", action="store_true", help="allow fewer than 30 scenes (trial runs)")
    a = p.parse_args()
    rep, md, tested = {}, ["# Test results", ""], set()
    for scenes, title in (("test", "30 unseen scenes"), ("changed", "Same 30 scenes, changed light, table and cube shades")):
        R, setups = {}, {}
        for b in NAMES:
            f = a.out / b / scenes / "episodes.json"
            if f.exists():
                R[b] = {r["id"]: r for r in json.loads(f.read_text())}
                setups[b] = {k: v for k, v in json.loads((f.parent / "setup.json").read_text()).items() if k != "model"}
        if not R:
            continue
        ids = sorted(next(iter(R.values())))
        n = len(ids)
        if any(sorted(r) != ids for r in R.values()) or (n != 30 and not a.partial):
            raise SystemExit(f"STOP: {scenes}: brains were not tested on the same 30 scenes: { {b: len(r) for b, r in R.items()} }")
        if any(R[b][i]["seed"] != R[next(iter(R))][i]["seed"] or R[b][i]["look"] != R[next(iter(R))][i]["look"] for b in R for i in ids) or len({json.dumps(s) for s in setups.values()}) > 1:
            raise SystemExit(f"STOP: {scenes}: seeds, looks or settings differ between brains")
        tested |= set(R)
        md += [f"## {title}", "", "| Brain | Full sorts | Correct cubes | Cubes lifted | Drops | Retries | Wrong bin | Off the table | Falls | Mean time of full sorts |", "|---|---|---|---|---|---|---|---|---|---|"]
        rep[scenes] = dict(scenes=n, brains={}, changes={})
        for b, r in R.items():
            r = [r[i] for i in ids]
            t = [x["time_s"] for x in r if x["success"]]
            s = dict(full_sorts=sum(x["success"] for x in r), **{k: sum(x[k] for x in r) for k in ("correct", "lifted", "drops", "retries", "wrong_bin", "off_table")}, falls=sum(x["robot_fell"] for x in r), mean_time_s=round(float(np.mean(t)), 1) if t else None,
                     by_source={k: f"{sum(x['success'] for x in r if x['source'] == k)}/{sum(x['source'] == k for x in r)}" for k in ("our clip", "random")})
            rep[scenes]["brains"][b] = s
            md.append(f"| {NAMES[b]} | {s['full_sorts']}/{n} | {s['correct']}/{3 * n} | {s['lifted']}/{3 * n} | {s['drops']} | {s['retries']} | {s['wrong_bin']} | {s['off_table']} | {s['falls']} | {'-' if not t else str(s['mean_time_s']) + ' s'} |")
        md += ["", "| Change | Full sorts | Correct cubes |", "|---|---|---|"]
        for x, y, label in (("base", "human", "B - A: did training help?"), ("control", "human", "B - C: did our videos help?"), ("base", "control", "C - A"),
                            ("base", "shifted", "B second try - A: did training help?"), ("human", "shifted", "B second try - B first try"),
                            ("base", "wide", "B third try - A: did training help?"), ("shifted", "wide", "B third try - B second try")):
            if x in R and y in R:
                g = {k: gain([R[x][i][k] for i in ids], [R[y][i][k] for i in ids], per) for k, per in (("success", 1), ("correct", 3))}
                rep[scenes]["changes"][f"{y}-{x}"] = g
                md.append(f"| {label} | " + " | ".join(f"{v['points']:+} points ({v['low']:+} to {v['high']:+})" for v in g.values()) + " |")
        md.append("")
    own = sum(s["source"] == "our clip" for s in json.loads((ROOT / "data/eval_layouts.json").read_text())["test"])
    md += ["Brackets: 95 % range. If it includes 0, the difference could be chance.", "",
           "## Limits", "- Simulation only. Cube weight and friction are assumed.",
           "- The robot stands freely and can fall. Walking and balance come from NVIDIA's Agile policy, the same for every brain, so few falls say nothing about our training.",
           "- To stay in its place at the table, the robot uses its exact body position from the simulator (never cube positions). A real robot would have to estimate it.",
           f"- {own} of the 30 scenes come from our own held-out clips, one layout each; the others are random.",
           *([] if "control" in tested else ["- Brain C (random plans) was not trained on the G1. So this shows what training on our videos gives over the untrained model, not that videos are better than other training data."]),
           "- The light changes per group of scenes, not per scene."]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.md").write_text("\n".join(md) + "\n", encoding="utf8")
    (a.out / "report.json").write_text(json.dumps(rep, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
