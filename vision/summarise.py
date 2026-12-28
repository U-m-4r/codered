"""Collect the plan files into qa_summary.csv (the dataset) and rejections.csv (removed or failing clips, and why)."""
import json
import pandas as pd
from common import OUT, ROOT, SPLIT

rows = []
for f in sorted([*OUT.glob("L*_clip_*.json"), *(ROOT / "data/rejected").glob("L*_clip_*.json")], key=lambda f: f.name):
    p = json.loads(f.read_text())
    k = p["picks"]
    rows.append(dict(clip_id=p["clip_id"], layout_id=p["layout_id"], split=p["split"], accepted=p["qa"]["accepted"],
                     failed_checks=";".join(p["qa"]["failed_checks"]), pick_order=" ".join(q["cube"] for q in k),
                     goals=" ".join(q["goal_bin"] for q in k), bins_left_to_right=" ".join(p["bin_order_left_to_right"]),
                     peak_height_cm=max((q["peak_height_cm"] for q in k), default=None),
                     markers_used=len(p["camera"]["markers_used"]), reprojection_px=p["camera"]["reprojection_px"], plan_file=f.name))
d = pd.DataFrame(rows)
d["reason"] = d.clip_id.str[-2:].astype(int).map(lambda n: SPLIT["excluded_clips"].get(n, ""))
bad = (d.reason != "") | ~d.accepted
d[bad][["clip_id", "layout_id", "failed_checks", "reason"]].to_csv(OUT / "rejections.csv", index=False)
d = d[~bad].drop(columns="reason")
d.to_csv(OUT / "qa_summary.csv", index=False)
print(d.groupby("split").agg(clips=("clip_id", "size"), layouts=("layout_id", "nunique")).to_string())
both = set(d[d.split == "train"].layout_id) & set(d[d.split == "test"].layout_id)
print("layouts in both train and test:", sorted(both) or "none")
