"""Count a finished round again with today's bin rule, from the saved cube positions.  Any environment with numpy.

  python eval/rescore.py results/round1_2026-12-13      -> <folder>/rescored.md and rescored.json
Why: until 28 Dec 2026 a cube counted only if its centre was less than 5.0 cm above the table. A cube that lies tilted in its bin can sit up to
5.16 cm high (standing on a corner on the bin's floor), so a few sorted cubes were missed. The rule changed after the scores were known, so the
old and the new count are always shown together, for every brain.
A scene that ran out of time with all three cubes in their bins now counts as a full sort. Only the last position is saved, not the second before it:
check the videos of the scenes listed in the report.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sim"))
from layout import COLOURS, ROOT, in_bin
from report import NAMES, gain


def rescore(r, bins):
    ok = {c: bool(in_bin(r["final_cubes"][i], bins[c])) for i, c in enumerate(COLOURS)}
    if lost := [c for c in COLOURS if r["cubes"][c] and not ok[c]]:
        raise SystemExit(f"STOP: {r['brain']} {r['id']}: {lost} counted before but not now")
    return {**r, "cubes": ok, "correct": sum(ok.values()), "success": r["success"] or (all(ok.values()) and not r["robot_fell"])}


def main(folder):
    scenes = {s["id"]: s for s in json.loads(next(f for f in (folder / "eval_layouts.json", ROOT / "data/eval_layouts.json") if f.exists()).read_text())["test"]}
    md, rep, found = ["# Round counted again with the corrected bin rule", "", "Made by `eval/rescore.py`; the reason is explained there. Old = the count on the day of the test.", ""], {}, []
    for name, title in (("test", "30 unseen scenes"), ("changed", "Same 30 scenes, changed light, table and cube shades")):
        old = {b: json.loads((folder / f"episodes/{b}_{name}.json").read_text()) for b in NAMES}
        new = {b: [rescore(r, scenes[r["id"]]["bins"]) for r in rs] for b, rs in old.items()}
        md += [f"## {title}", "", "| Brain | Full sorts, old | Full sorts, new | Correct cubes, old | Correct cubes, new |", "|---|---|---|---|---|"]
        rep[name] = dict(brains={}, changes={})
        for b in NAMES:
            n = [[sum(r[k] for r in x[b]) for x in (old, new)] for k in ("success", "correct")]
            rep[name]["brains"][b] = dict(full_sorts_old=n[0][0], full_sorts=n[0][1], correct_old=n[1][0], correct=n[1][1])
            md.append(f"| {NAMES[b]} | {n[0][0]}/30 | **{n[0][1]}/30** | {n[1][0]}/90 | **{n[1][1]}/90** |")
            for o, r in zip(old[b], new[b]):
                if more := [c for c in COLOURS if r["cubes"][c] and not o["cubes"][c]]:
                    found.append(f"- {b}, {name}, {r['id']}: {' and '.join(more)}" + (" -> now a full sort" if r["success"] and not o["success"] else ""))
        md += ["", "| Change, new count | Full sorts | Correct cubes |", "|---|---|---|"]
        for x, y, label in (("base", "human", "B - A: did training help?"), ("control", "human", "B - C: did our videos help?")):
            g = {k: gain([r[k] for r in new[x]], [r[k] for r in new[y]], per) for k, per in (("success", 1), ("correct", 3))}
            rep[name]["changes"][f"{y}-{x}"] = g
            md.append(f"| {label} | " + " | ".join(f"{v['points']:+} points ({v['low']:+} to {v['high']:+})" for v in g.values()) + " |")
        md.append("")
    md += ["Brackets: 95 % range. If it includes 0, the difference could be chance.", "", "## Cubes that were missed before", *found]
    if (note := folder / "rescored_check.txt").exists():
        md += ["", note.read_text(encoding="utf8").strip()]
    (folder / "rescored.md").write_text("\n".join(md) + "\n", encoding="utf8", newline="\n")
    (folder / "rescored.json").write_text(json.dumps(rep, indent=1) + "\n", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
