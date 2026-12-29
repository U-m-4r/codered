"""Replay retargeted plans in physics only (no camera) and score them: does the hand really hold and place the cubes?

  sim\\run.ps1 replay.py --kind human          results -> data/waypoints/sim_check_human.json
  sim\\run.ps1 replay.py --kind human --ids L01_clip_01 --visualizer kit       watch one
"""
import argparse, json, time
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser()
p.add_argument("--kind", default="human", help="human, control, or a folder of waypoint files")
p.add_argument("--ids", nargs="*")
p.add_argument("--max_envs", type=int, default=50)
p.add_argument("--jitter_mm", type=float, default=0.0, help="move every cube by up to this much from its planned place")
p.add_argument("--trace", action="store_true", help="print the cube and the arm's tracking error through every grab")
p.add_argument("--compare", action="store_true", help="act every plan out four ways: with and without arm correction and position holding")
add_launcher_args(p)
a = p.parse_args()

import numpy as np
import isaaclab.sim as sim_utils
from layout import COLOURS, CUBE, PHYSICS_HZ, PARTS, ROOT, TABLE_TOP, Trajectory, arrivals, in_bin, load

plans = [d for d in load(a.kind) if not a.ids or d["source_id"] in a.ids]
cfg = sim_utils.SimulationCfg(device=a.device, dt=1 / PHYSICS_HZ)
if a.compare:
    plans = [d for d in plans for _ in range(4)]
res, t0, rng = [], time.time(), np.random.default_rng(0)
with launch_simulation(cfg, a):
    from scene import Workspace
    sim = sim_utils.SimulationContext(cfg)
    if a.visualizer:
        sim.set_camera_view([1.5, 0.9, 1.8], [0.35, 0.0, 1.0])
    n = min(a.max_envs, len(plans))
    ws = Workspace(sim, n)
    for k in range(0, len(plans), n):
        batch = plans[k:k + n]
        real = len(batch)
        batch = batch + [batch[-1]] * (n - real)
        lay = [dict(bins=d["bins"], cubes={c: (np.array(v) + np.r_[rng.uniform(-1, 1, 2) * a.jitter_mm / 1000, 0]).tolist() for c, v in d["cubes"].items()}) for d in batch]
        tr = [Trajectory(d) for d in batch]
        q0 = np.stack([x(0) for x in tr])
        ws.reset(lay, q0, arrivals([d["source_id"] for d in batch]))
        ws.walk_in(q0)
        arrived = ws.pose()
        print("[walk] stopped off its place by up to", np.abs(arrived[:, [0, 1, 3]] * [1000, 1000, 57.3]).max(0).round(), "mm, mm, deg; moved cubes:", int((np.abs(ws.cubes() - np.array([[l["cubes"][c] for c in COLOURS] for l in lay])).max((1, 2)) > 0.005).sum()), "fallen:", int((arrived[:, 2] < 0.55).sum()), flush=True)
        t, note = 0.0, [{} for _ in batch]
        miss = [[] for _ in batch]
        todo, drift = [list(x.events) for x in tr], np.zeros((n, 3))
        if a.compare:
            ws.fix, ws.keep = np.arange(n) % 4 % 2 == 1, np.arange(n) % 4 >= 2
        ws.start(tr)
        while ws.playing().any() and t < 1.6 * max(x.duration for x in tr):
            ws.play(render=bool(a.visualizer))
            drift = np.maximum(drift, np.abs(ws.pose()[:, [0, 1, 3]])) if round(t / ws.dt) % 20 == 0 else drift
            t += ws.dt
            if a.compare and round(t / ws.dt) % 200 == 0:
                print(f"[yaw] {t:4.0f} s", (ws.pose()[:8] * [1000, 1000, 1000, 57.3]).round()[:, [0, 1, 3]].astype(int).tolist(), [x[0][3] if x else "" for x in todo[:8:4]], flush=True)
            c = None
            if a.trace and round(t / ws.dt) % 18 == 0:
                q, cc, pel = ws.joints(), ws.cubes(), ws.pose()
                for i, ev in enumerate(todo):
                    if ev and ev[0][3] in ("grasp", "close", "lift"):
                        _, pick, col, name, arm = ev[0]
                        s = PARTS[f"{arm}_arm"]
                        f = PARTS[f"{arm}_hand"]
                        dq = np.degrees(q[i] - ws.q_plan[i])
                        print(f"[trace] {batch[i]['source_id']} {pick} {col:5} {name:5} t={t:5.2f} cube moved {((cc[i, COLOURS.index(col)] - np.array(lay[i]['cubes'][col])) * 1000).round(1)} mm  pelvis {(pel[i] * [1000, 1000, 1000, 57.3]).round(1)}  arm err {dq[s].round(1)}  fingers {q[i][f].round(2)} want {ws.q_plan[i][f].round(2)}", flush=True)
            for i, ev in enumerate(todo):
                while ev and ws.t[i] >= ev[0][0]:
                    _, pick, col, name, arm = ev.pop(0)
                    if name in ("grasp", "release"):
                        miss[i].append(int(1000 * ws.steady.miss[i, 0 if arm == "left" else 1]))
                    if name in ("lift", "carry", "lower"):
                        c = ws.cubes() if c is None else c
                        if c[i, COLOURS.index(col), 2] - TABLE_TOP < (0.10 if name != "lower" else 0.07) and col not in note[i]:
                            note[i][col] = f"lost at {name} ({arm} arm, pick {pick})"
        print(f"[replay] plans take {max(x.duration for x in tr):.0f} s at most, ran {t:.0f} s, unfinished {int(ws.playing().sum())}", flush=True)
        fell = ws.pose()[:, 2] < 0.55
        final = ws.cubes()
        for i, d in enumerate(batch[:real]):
            ok = {c: bool(in_bin(final[i, j], d["bins"][c])) for j, c in enumerate(COLOURS)}
            res.append(dict(id=d["source_id"], success=all(ok.values()) and not fell[i], fell=bool(fell[i]), cubes=ok, duration_s=round(tr[i].duration, 1), finished=bool(ws.t[i] >= tr[i].duration), hand_off_mm=miss[i], drift=(drift[i] * [1000, 1000, 57.3]).round().tolist(),
                            problems={c: note[i].get(c, "held, but landed outside the bin") for c, v in ok.items() if not v}, final=final[i].round(3).tolist()))
            if not all(ok.values()):
                print(f"[replay] {d['source_id']}: {sum(ok.values())}/3 {'FELL ' if fell[i] else ''}{res[-1]['problems']}", flush=True)
        print(f"[replay] {k + real}/{len(plans)} done, {time.time() - t0:.0f} s", flush=True)
    if a.compare:
        for m, name in enumerate(("nothing", "arm correction", "position holding", "both")):
            r = res[m::4]
            print(f"[compare] {name}: full {sum(x['success'] for x in r)}/{len(r)}, cubes {sum(sum(x['cubes'].values()) for x in r)}/{3 * len(r)}, fell {sum(x['fell'] for x in r)}, drift median {np.median([x['drift'] for x in r], 0)} worst {np.max([x['drift'] for x in r], 0)} (mm, mm, deg)", flush=True)
    print(f"[replay] {a.kind} (jitter {a.jitter_mm:g} mm): {sum(r['success'] for r in res)}/{len(res)} full sorts, {sum(sum(r['cubes'].values()) for r in res)}/{3 * len(res)} cubes", flush=True)
    (ROOT / "tests/out/last_replay.json").write_text(json.dumps(res))
    if not a.ids and not a.jitter_mm and not a.compare and a.kind in ("human", "control"):
        (ROOT / f"data/waypoints/sim_check_{a.kind}.json").write_text(json.dumps(res, indent=1))
