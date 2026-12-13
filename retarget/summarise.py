"""Check the motion between waypoints, write retarget_summary.csv, and plot the paths over the table."""
import json
from multiprocessing import Pool
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plan_to_waypoints import G, HALF, ROOT, arms
from real2sim import CFG, TABLE_Z

W = ROOT / "data/waypoints"


def between(f):
    """Move the joints in straight lines between waypoints: lowest hand point and closest approach to standing cubes."""
    d = json.loads(f.read_text())
    d["qa"]["problems"] = [q for q in d["qa"]["problems"] if not q.startswith("between")]
    low, touch, jump, moved = 9.0, 0.0, 0.0, set()
    for k in (1, 2, 3):
        ws = [w for w in d["waypoints"] if w["pick"] == k and "grip_xyz" in w]
        a = arms()[ws[0]["arm"]]
        boxes = [(np.array(p), HALF) for c, p in d["cubes"].items() if c != ws[0]["cube"] and c not in moved]
        Q = [np.array([w["joints"][n] for n in a.names]) for w in ws]
        for p, q in zip(Q, Q[1:]):
            jump = max(jump, float(np.degrees(np.abs(q - p).max())))
            for s in np.linspace(0, 1, 8):
                v = p + s * (q - p)
                low = min(low, a.lowest(v) - TABLE_Z)
                touch = max([touch] + [a.inside(v, b) for b in boxes])
        moved.add(ws[0]["cube"])
    if low < 0:
        d["qa"]["problems"].append("between waypoints: hand goes below the table")
    if touch > 0.002:
        d["qa"]["problems"].append("between waypoints: hand touches another cube")
    d["qa"]["accepted"] = not d["qa"]["problems"]
    f.write_text(json.dumps(d, indent=1))
    return dict(id=d["source_id"], kind=d["kind"], layout=d["layout_id"], accepted=d["qa"]["accepted"], problems="; ".join(d["qa"]["problems"][:3]),
                arms=" ".join(next(w["arm"] for w in d["waypoints"] if w["pick"] == k and w["name"] == "grasp") for k in (1, 2, 3)), duration_s=d["waypoints"][-1]["t"],
                lowest_hand_mm=round(low * 1000, 1), cube_overlap_mm=round(touch * 1000, 1), biggest_joint_step_deg=round(jump))


def plot(files, title, out):
    fig, ax = plt.subplots(2, 5, figsize=(19, 8.5), sharex=True, sharey=True)
    for a, f in zip(ax.flat, files):
        d = json.loads(f.read_text())
        col = dict(red="#d62728", green="#2ca02c", blue="#1f77b4")
        a.axhline(CFG["robot"]["table_near_edge_m"], color="k", lw=1)
        a.plot(0, 0, "k^", ms=12)
        for c, (x, y, _) in d["bins"].items():
            a.add_patch(plt.Rectangle((-y - .0525, x - .0525), .105, .105, fill=False, ec=col[c], lw=2))
        for c, (x, y, _) in d["cubes"].items():
            a.add_patch(plt.Rectangle((-y - HALF, x - HALF), 2 * HALF, 2 * HALF, color=col[c]))
        for k in (1, 2, 3):
            ws = [w for w in d["waypoints"] if w["pick"] == k and "grip_xyz" in w]
            p = np.array([w["grip_xyz"] for w in ws])
            a.plot(-p[:, 1], p[:, 0], "-o", ms=3, color=col[ws[0]["cube"]])
            a.text(-p[0, 1], p[0, 0] - .055, f"{k} {ws[0]['arm'][0].upper()}", ha="center", fontsize=9)
        a.set(title=d["source_id"] + ("" if d["qa"]["accepted"] else "  REJECTED"), aspect="equal", xlim=(-.36, .36), ylim=(-.04, .64))
    fig.suptitle(title + "   (seen from above, robot at the triangle facing up; number = pick order, L/R = arm; metres)")
    fig.tight_layout()
    fig.savefig(out, dpi=75)


if __name__ == "__main__":
    H, C = sorted((W / "human").glob("*.json")), sorted((W / "control").glob("*.json"))
    with Pool(8) as p:
        t = pd.DataFrame(p.map(between, H + C, chunksize=4))
    t.to_csv(W / "retarget_summary.csv", index=False)
    print(t.groupby(["kind", "accepted"]).agg(n=("id", "size"), low=("lowest_hand_mm", "min"), overlap=("cube_overlap_mm", "max"), step=("biggest_joint_step_deg", "max"), secs=("duration_s", "median")))
    g = t[t.accepted]
    print("accepted but hand grazes something between waypoints:", g[(g.lowest_hand_mm < 0) | (g.cube_overlap_mm > 2)][["id", "lowest_hand_mm", "cube_overlap_mm"]].values.tolist())
    print("accepted per layout:", g[g.kind == "human"].groupby("layout").size().to_dict())
    ok = set(g.id)
    plot([next(f for f in H if f.stem.startswith(f"L{i:02d}") and f.stem in ok) for i in range(1, 11)], "Brain B: waypoints from our videos", W / "human_paths.png")
    plot([f for f in C if f.stem in ok][:10], "Brain C: waypoints from random plans", W / "control_paths.png")
