"""Plan file -> robot waypoints, with a reach check on every point.

  python retarget/plan_to_waypoints.py human      our videos      -> data/waypoints/human/
  python retarget/plan_to_waypoints.py control    random plans    -> data/waypoints/control/

From the plan:  start positions, goal bins, pick order, shape and timing of the carry path.
Chosen here:    lift height, grip, which arm, and the joint angles (IK). No human wrist or joint angles are copied.
Test clips only get their cube and bin positions converted, never waypoints.
"""
import hashlib
import json
import sys
from multiprocessing import Pool
import numpy as np
from arm import Arm, Hand, Robot
from real2sim import CFG, ROOT, TABLE_Z, matrix, to_robot

G, P, L = CFG["grasp"], CFG["path"], CFG["limits"]
HALF = G["object_width_m"] / 2
SRC = {"human": ROOT / "data/extracted", "control": ROOT / "data/control_plans"}
CFG_HASH = hashlib.sha256((ROOT / "configs/retarget.yaml").read_bytes()).hexdigest()[:8]
_arms = None


def arms():
    global _arms
    if _arms is None:
        r = Robot(CFG["robot"]["name"], CFG["robot"]["base_height_m"])
        _arms = {}
        for s in ("left", "right"):
            hand = Hand(r, s)
            joints, centre, axis = hand.solve_grip(G["object_width_m"])
            opened = hand.solve_grip(G["open_width_m"])[0]
            shape = np.vstack([hand.points(list(j.values())) for j in (joints, opened)])      # must be clear open and closed
            _arms[s] = Arm(r, s, centre, axis, shape, TABLE_Z)
            _arms[s].grip_joints = dict(closed=joints, open=opened)
    return _arms


def choose_arm(bin_xyz, cube_xyz):
    """Left bin -> left arm, right bin -> right arm, middle bin -> the arm on the cube's side."""
    y = bin_xyz[1] if abs(bin_xyz[1]) > 0.10 else cube_xyz[1]
    return "left" if y > 0 else "right"


def carry(path_cm, cube, bin_):
    """Human path across the table, evenly resampled, starting at the cube and ending over the bin centre."""
    p = np.array([to_robot(x, y)[:2] for x, y, _ in path_cm])
    p = np.vstack([cube[:2], p[1:-1], bin_[:2]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-6]
    s = np.linspace(0, d[-1], P["carry_points"] + 1)
    return np.column_stack([np.interp(s, d[keep], p[keep, k]) for k in (0, 1)])


def waypoints(plan):
    grip_z, out, t = TABLE_Z + G["grip_height_m"], [], 0.0
    lift, drop = grip_z + G["lift_height_m"], grip_z + G["release_height_m"]
    for k in plan["picks"]:
        cube, bin_ = to_robot(*plan["initial_cubes"][k["cube"]]), to_robot(*plan["bins"][k["goal_bin"]])
        arm, ph = choose_arm(bin_, cube), {n: b - a for n, (a, b) in k["phases_s"].items()}
        c = carry(k["path_xyh_cm"], cube, bin_)
        at = lambda xy, z: [float(xy[0]), float(xy[1]), float(z)]
        steps = [("pre_grasp", at(cube, grip_z + G["pre_grasp_above_m"]), "open", ph["approach"]),
                 ("grasp", at(cube, grip_z), "open", ph["grasp"] / 2), ("close", at(cube, grip_z), "closed", None),
                 ("lift", at(cube, lift), "closed", ph["lift"])]
        steps += [("carry", at(q, lift), "closed", (ph["lift"] + ph["transfer"]) / P["carry_points"]) for q in c[1:]]
        steps += [("lower", at(bin_, drop), "closed", ph["release"] / 2), ("release", at(bin_, drop), "open", None),
                  ("retreat", at(bin_, lift), "open", ph["release"] / 2)]
        prev = None
        for name, p, hand, human_s in steps:
            if human_s is None:
                dt = P["grip_time_s"]
            else:
                dist = np.linalg.norm(np.subtract(p, prev)) if prev else 0.3
                floor = 0.1 if name == "carry" else P["min_segment_s"]
                dt = max(human_s * P["slow_down"], dist / P["max_speed_m_s"], floor)
            t, prev = t + dt, p
            out.append(dict(pick=k["order"], cube=k["cube"], goal_bin=k["goal_bin"], arm=arm, name=name, t=round(t, 3),
                            grip_xyz=[round(v, 4) for v in p], hand=hand))
    return out


def problems(a, w, q, err, tilt, slope, floor, boxes, prev):
    n = a.pose(q)[1]
    yaw = float(np.degrees(np.arctan2(n[1], n[0])))
    off = abs((yaw + 45) % 90 - 45)
    w["joints"] = dict(zip(a.names, np.round(q, 4).tolist()))
    w["check"] = dict(position_error_mm=round(err * 1000, 1), tilt_deg=round(tilt, 1), grip_slope_deg=round(slope, 1), grip_yaw_deg=round(yaw, 1),
                      hand_above_table_mm=round((a.lowest(q) - TABLE_Z) * 1000, 1))
    bad = []
    if err > L["position_error_m"]:
        bad.append(f"out of reach by {err * 1000:.0f} mm")
    if a.lowest(q) < floor - 0.003:
        bad.append(f"hand {(floor - a.lowest(q)) * 1000:.0f} mm too low")
    if any(a.inside(q, b) > 0.003 for b in boxes):
        bad.append("hand touches another cube")
    if w["name"] == "grasp" and (slope > L["grip_slope_deg"] or off > L["grip_yaw_off_cube_deg"]):
        bad.append(f"grip not lined up with the cube (slope {slope:.0f}, yaw off {off:.0f} deg)")
    if prev is not None and np.degrees(np.abs(q - prev).max()) > L["joint_step_deg"]:
        bad.append(f"arm jumps by {np.degrees(np.abs(q - prev).max()):.0f} deg")
    return [f"pick {w['pick']} {w['name']}: {b}" for b in bad]


def solve_pick(ws, boxes):
    """Joint angles for one pick. The grab is the hardest point, so it is solved first from several starting postures;
    the rest follows outward from it so that neighbouring points stay close. Keeps the posture with the fewest problems."""
    a = arms()[ws[0]["arm"]]
    g = next(i for i, w in enumerate(ws) if w["name"] == "grasp")
    rng = np.random.default_rng(0)
    starts = [a.rest] + [np.clip(a.rest + rng.normal(0, 0.9, len(a.names)), a.lo, a.hi) for _ in range(P["postures_tried"])]

    def solve(w, start, prev):
        low = w["name"] in ("grasp", "close")
        floor = TABLE_Z + (L["table_clearance_m"] if low else L["travel_clearance_m"])
        r = a.ik(np.array(w["grip_xyz"]), G["max_tilt_deg"], start, align=w["name"] in ("pre_grasp", "grasp", "close"), floor=floor,
                 obstacles=boxes, only_start=True)
        return r[0], problems(a, w, *r, floor, boxes, prev)

    best = None
    for s0 in starts:
        trial = [dict(w) for w in ws]
        q, bad = solve(trial[g], s0, None)
        if best is not None and len(bad) >= len(best[1]):
            continue
        for order in (range(g - 1, -1, -1), range(g + 1, len(ws))):
            last = q
            for i in order:
                last, b = solve(trial[i], last, last)
                bad = bad + b
        if best is None or len(bad) < len(best[1]):
            best = trial, bad
        if not bad:
            break
    return best


def check(wps, cubes):
    """Solve and check every pick; waypoints get their joint angles. Returns the reasons for any failure."""
    bad, moved, out = [], set(), []
    for k in sorted({w["pick"] for w in wps}):
        ws = [w for w in wps if w["pick"] == k]
        boxes = [(np.array(p), HALF + L["cube_clearance_m"]) for c, p in cubes.items() if c != ws[0]["cube"] and c not in moved]
        ws, b = solve_pick(ws, boxes)
        moved.add(ws[0]["cube"])
        out, bad = out + ws, bad + b
    wps[:] = out
    return bad


def convert(job):
    kind, f = job
    plan = json.loads(f.read_text())
    out = dict(source_id=plan["clip_id"], source_plan=f.name, kind=kind, layout_id=plan["layout_id"], split=plan["split"],
               retarget_config=CFG_HASH, robot=CFG["robot"]["name"], frame="robot: x forward, y left, z up, metres, origin on the floor under the pelvis",
               table_to_robot=matrix(), cubes={c: to_robot(*v, G["object_width_m"] / 2).round(4).tolist() for c, v in plan["initial_cubes"].items()},
               bins={c: to_robot(*v).round(4).tolist() for c, v in plan["bins"].items()})
    if plan["split"] == "train":
        if not plan["qa"]["accepted"]:
            raise ValueError(f"{f.name} did not pass the vision checks")
        out["waypoints"] = waypoints(plan)
        bad = check(out["waypoints"], out["cubes"])
        out["qa"] = dict(accepted=not bad, problems=bad)
        out["hand_joints"] = {s: a.grip_joints for s, a in arms().items()}
    d = ROOT / "data/waypoints" / (kind if plan["split"] == "train" else "test_layouts")
    d.mkdir(parents=True, exist_ok=True)
    (d / f.name).write_text(json.dumps(out, indent=1))
    return plan["clip_id"], plan["split"], out.get("qa")


if __name__ == "__main__":
    for kind in sys.argv[1:] or ["human", "control"]:
        files = [f for f in sorted(SRC[kind].glob("*.json"))]
        with Pool(8) as pool:
            res = pool.map(convert, [(kind, f) for f in files], chunksize=2)
        tr = [r for r in res if r[1] == "train"]
        print(f"{kind}: {sum(r[2]['accepted'] for r in tr)} of {len(tr)} plans fully reachable, {len(res) - len(tr)} test layouts (positions only)")
        for r in tr:
            if not r[2]["accepted"]:
                print("  ", r[0], r[2]["problems"][:3])
