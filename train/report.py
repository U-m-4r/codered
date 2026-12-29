"""Proof that training really changed the robot brain, and that B and C were trained the same way.  Run after both trainings.

  python train/report.py        -> outputs/training_report.json  and  outputs/training_loss.png
1. Settings, code versions, base model, demo count and steps must match; only the data may differ.
2. Frozen parts must be bit-identical to NVIDIA's model; trained parts must have moved.
"""
import argparse
import csv
import json
import re
from pathlib import Path
from gr00t_env import BASE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
TRAINED_TOP = "language, top layers"
GROUPS = {"vision (frozen)": ("backbone.model.vision_model", "backbone.model.mlp1"), "language, rest (frozen)": ("backbone.model.language_model",),
          TRAINED_TOP: (), "state and action layers": ("action_head.state_encoder", "action_head.action_", "action_head.position_embedding"),
          "action model": ("action_head.model", "action_head.vlln")}


def group(k, first_trained):
    """N1.6 trains its top language layers even with tune_llm off."""
    m = re.match(r"backbone\.model\.language_model\.model\.layers\.(\d+)\.", k)
    if m and int(m[1]) >= first_trained:
        return TRAINED_TOP
    return next(g for g, pre in GROUPS.items() if k.startswith(pre))


def tensors(folder):
    return {k: f for f in sorted(Path(folder).glob("*.safetensors")) for k in safe_open(f, "pt").keys()}


def change(base, new):
    """Size of the change relative to the size of the original numbers, per part of the model."""
    a, b = tensors(base), tensors(new)
    if a.keys() != b.keys():
        raise SystemExit(f"STOP: {new} does not have the same parts as {base}")
    c = json.loads((Path(base) / "config.json").read_text())
    first = c["select_layer"] - c["tune_top_llm_layers"]
    files = {f: safe_open(f, "pt") for f in {*a.values(), *b.values()}}
    diff, size, moved = ({g: 0.0 for g in GROUPS} for _ in range(3))
    for k in a:
        g = group(k, first)
        x, y = files[a[k]].get_tensor(k), files[b[k]].get_tensor(k)
        if g.endswith("(frozen)"):
            moved[g] += 0 if torch.equal(x, y) else 1
            continue
        x, y = x.float(), y.float()
        diff[g] += (y - x).square().sum().item()
        size[g] += x.square().sum().item()
    return {g: f"{int(moved[g])} tensors changed" if g.endswith("(frozen)") else round(100 * (diff[g] / size[g]) ** 0.5, 3) for g in GROUPS}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    p.add_argument("--base", default=BASE)
    a = p.parse_args()
    runs = {b: json.loads((a.out / b / "run.json").read_text()) for b in ("human", "control") if (a.out / b / "run.json").exists()}
    for b, r in runs.items():
        if not r.get("finished"):
            raise SystemExit(f"STOP: {b} has not finished training")
    h, c = runs["human"], runs.get("control")
    same = {} if not c else {k: h[k] == c[k] for k in ("settings", "base", "gr00t_commit", "torch", "gpu")} | {"demos": h["data"]["demos"] == c["data"]["demos"]}
    differs = {} if not c else {"data": h["data"]["sha256"] != c["data"]["sha256"]}
    step = h["settings"]["max_steps"]
    rep = dict(matched=all(same.values()) and all(differs.values()) if c else None, same=same, differs=differs, data={b: r["data"] for b, r in runs.items()}, hours={b: r["hours"] for b, r in runs.items()},
               change_percent={b: change(a.base, a.out / b / f"checkpoint-{step}") for b in runs})
    rep["frozen_parts_untouched"] = all(v.startswith("0 ") for x in rep["change_percent"].values() for g, v in x.items() if g.endswith("(frozen)"))
    (a.out / "training_report.json").write_text(json.dumps(rep, indent=2))
    plt.figure(figsize=(7, 4))
    for b, label, col in (("human", "B: our videos", "#1f6fb4"), ("control", "C: random plans", "#d9822b")):
        if b not in runs:
            continue
        rows = list(csv.DictReader(open(a.out / b / "loss.csv")))
        plt.plot([int(r["step"]) for r in rows], [float(r["loss"]) for r in rows], label=label, color=col, lw=1.3)
    plt.yscale("log"), plt.xlabel("training step"), plt.ylabel("training loss"), plt.legend(), plt.grid(alpha=.3), plt.tight_layout()
    plt.savefig(a.out / "training_loss.png", dpi=150)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
