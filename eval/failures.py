"""Where does each brain go wrong?  Laptop environment (needs matplotlib).

  python eval/failures.py results/round1_2026-12-13      a saved round
  python eval/failures.py outputs/eval                   a fresh one
Writes failures.md, failures_steps.png and failures_end.png into that folder. Uses today's bin rule (sim/layout.py).
"""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sim"))
from layout import COLOURS, CUBE, ROOT, TABLE_TOP, in_bin

BRAINS = dict(base="A: untrained", human="B: our videos", control="C: random plans")
SCENES = dict(test="Normal scenes", changed="Changed light and colours")
BRAIN_INK = dict(base="#257de0", human="#f47230", control="#00b894")
ENDS = dict(right=("In its own bin", "#008a17"), wrong=("In a wrong bin", "#ec4647"), high=("On a bin's edge or still held", "#6a4ce2"),
            table=("Moved, but left on the table or floor", "#f2a600"), start=("Still at its start", "#b9b9b9"))
STEPS = ("touched", "lifted", "right")
INK, SOFT = "#191919", "#666666"


def ending(xyz, colour, scene):
    """Where one cube was when the test ended."""
    xyz, home = np.array(xyz), [c for c in COLOURS if in_bin(xyz, scene["bins"][c])]
    if home:
        return "right" if home == [colour] else "wrong"
    if xyz[2] > TABLE_TOP + CUBE / 2 + 0.015:                  # clearly above the table, same limit as "put down" in scoring.py
        return "high"
    return "start" if np.linalg.norm(xyz[:2] - scene["cubes"][colour][:2]) <= 0.02 and xyz[2] > TABLE_TOP - 0.05 else "table"


def load(folder, brain, scenes):
    f = next((f for f in (folder / f"episodes/{brain}_{scenes}.json", folder / brain / scenes / "episodes.json") if f.exists()), None)
    return json.loads(f.read_text()) if f else None


def analyse(runs, layouts):
    n = 3 * len(runs)
    ends = [(r["id"], c, ending(r["final_cubes"][i], c, layouts[r["id"]])) for r in runs for i, c in enumerate(COLOURS)]
    count = {e: sum(x[2] == e for x in ends) for e in ENDS}
    return dict(cubes=n, touched=sum(r["touched"] for r in runs), lifted=sum(r["lifted"] for r in runs), drops=sum(r["drops"] for r in runs), ends=count, right=count["right"],
                by_colour={c: sum(x[1] == c and x[2] == "right" for x in ends) for c in COLOURS}, examples={e: sorted({x[0] for x in ends if x[2] == e}) for e in ENDS})


def clean(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=SOFT, labelsize=10)


def plot_steps(R, out):
    fig, axes = plt.subplots(1, len(R), figsize=(5.4 * len(R), 4.2), sharey=True, squeeze=False)
    for ax, (s, by) in zip(axes[0], R.items()):
        for j, b in enumerate(by):
            for k, step in enumerate(STEPS):
                v = by[b][step] / by[b]["cubes"] * 100
                x = k + (j - (len(by) - 1) / 2) * 0.27
                ax.bar(x, v, 0.25, color=BRAIN_INK[b], label=BRAINS[b] if k == 0 else None)
                ax.text(x, v + 1.5, f"{v:.0f}", ha="center", color=INK, fontsize=9)
        clean(ax)
        ax.set_xticks(range(3), ["Touched", "Lifted", "In the right bin"])
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#e6e6e6", lw=.8)
        ax.set_axisbelow(True)
        ax.set_title(SCENES[s], fontsize=11, color=INK, loc="left")
    axes[0][0].set_ylabel("% of all cubes", color=SOFT)
    fig.suptitle("How far each cube got", x=.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower left", ncols=3, frameon=False, fontsize=10, labelcolor=INK)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


def plot_ends(R, out):
    rows = [(s, b) for s in R for b in R[s]]
    fig, ax = plt.subplots(figsize=(10.8, .55 * len(rows) + 2.1))
    y, ys, last = 0.0, [], None
    for s, b in rows:
        y += 1 if s == last else 1.7
        if s != last:
            ax.text(0, y - .75, SCENES[s], color=INK, fontsize=11)
        last, left = s, 0
        ys.append(y)
        for e, (name, col) in ENDS.items():
            v = R[s][b]["ends"][e]
            ax.barh(y, v, .62, left=left, color=col, edgecolor="white", lw=1.5, label=name if len(ys) == 1 else None)
            if v >= 5:
                ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=10, color=INK if e in ("table", "start") else "white")
            left += v
    clean(ax)
    ax.set_yticks(ys, [BRAINS[b] for _, b in rows], color=INK)
    ax.set_xticks([])
    ax.set_xlim(0, max(R[s][b]["cubes"] for s, b in rows))
    ax.invert_yaxis()
    fig.suptitle("Where the cubes were when the test ended", x=.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower left", ncols=3, frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, .11, 1, 1))
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


def main(folder):
    layouts = {s["id"]: s for s in json.loads(next(f for f in (folder / "eval_layouts.json", ROOT / "data/eval_layouts.json") if f.exists()).read_text())["test"]}
    R = {s: {b: analyse(r, layouts) for b in BRAINS if (r := load(folder, b, s))} for s in SCENES}
    R = {s: v for s, v in R.items() if v}
    if not R:
        sys.exit(f"STOP: no scores found in {folder}")
    plot_steps(R, folder / "failures_steps.png")
    plot_ends(R, folder / "failures_end.png")
    md = ["# Where each brain goes wrong", "", "Made by `eval/failures.py` from the saved scores and cube positions, with the corrected bin rule.", "", "![How far each cube got](failures_steps.png)", "",
          "![Where the cubes ended](failures_end.png)", ""]
    for s, by in R.items():
        md += [f"## {SCENES[s]}", "", "| Brain | Touched | Lifted | In the right bin | Touched but never lifted | Lifted but not in the right bin | Drops |", "|---|---|---|---|---|---|---|"]
        for b, a in by.items():
            md.append(f"| {BRAINS[b]} | {a['touched']}/{a['cubes']} | {a['lifted']} | {a['right']} | {a['touched'] - a['lifted']} | {a['lifted'] - a['right']} | {a['drops']} |")
        md += ["", "| Brain | " + " | ".join(n for n, _ in ENDS.values()) + " |", "|---" * (len(ENDS) + 1) + "|"]
        md += [f"| {BRAINS[b]} | " + " | ".join(str(a["ends"][e]) for e in ENDS) + " |" for b, a in by.items()]
        md += ["", "In the right bin, by colour: " + "; ".join(f"{BRAINS[b]}: " + ", ".join(f"{c} {n}" for c, n in a["by_colour"].items()) for b, a in by.items() if a["right"]) + ".", ""]
        for b, a in by.items():
            if a["lifted"]:
                loss = {"never touching them": a["cubes"] - a["touched"], "touching them but not lifting them": a["touched"] - a["lifted"], "lifting them but not getting them into the right bin": a["lifted"] - a["right"]}
                worst = max(loss, key=loss.get)
                md.append(f"- **{BRAINS[b]}** loses most cubes by {worst}: {loss[worst]} of {a['cubes'] - a['right']} lost. "
                          f"Of the cubes it lifts, {a['right'] / a['lifted']:.0%} end in the right bin. Scenes to watch, wrong bin: {', '.join(a['examples']['wrong']) or 'none'}.")
        md.append("")
    md += ["## How to read this", "- Touched = the cube moved more than 2 cm at some time. Lifted = its centre rose more than 3 cm.",
           "- The second chart looks only at the end of the test. A cube that was dropped and picked up again counts where it ended.",
           "- A cube put into a wrong bin and one lost on the way are both in \"lifted but not in the right bin\"; the second chart separates them.",
           "- This shows where cubes are lost, not why."]
    (folder / "failures.md").write_text("\n".join(md) + "\n", encoding="utf8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
