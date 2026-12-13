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
add_launcher_args(p)
a = p.parse_args()

import numpy as np
import isaaclab.sim as sim_utils
from layout import COLOURS, CUBE, ROOT, TABLE_TOP, Trajectory, in_bin, load

plans = [d for d in load(a.kind) if not a.ids or d["source_id"] in a.ids]
cfg = sim_utils.SimulationCfg(device=a.device, dt=1 / 120)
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
        ws.reset(lay, np.stack([x(0) for x in tr]))
        t, note = 0.0, [{} for _ in batch]
        todo = [list(x.events) for x in tr]
        while t < max(x.duration for x in tr):
            ws.step(np.stack([x(t) for x in tr]), render=bool(a.visualizer))
            t += ws.dt
            c = None
            if a.trace and round(t / ws.dt) % 18 == 0:
                q, cc = ws.joints(), ws.cubes()
                for i, ev in enumerate(todo):
                    if ev and ev[0][3] in ("grasp", "close", "lift"):
                        _, pick, col, name, arm = ev[0]
                        s = slice(0, 7) if arm == "left" else slice(7, 14)
                        f = [14, 30, 31] if arm == "left" else [22, 33, 34]
                        dq = np.degrees(q[i] - tr[i](t))
                        print(f"[trace] {batch[i]['source_id']} {pick} {col:5} {name:5} t={t:5.2f} cube moved {((cc[i, COLOURS.index(col)] - np.array(lay[i]['cubes'][col])) * 1000).round(1)} mm  arm err {dq[s].round(1)}  fingers {q[i][f].round(2)} want {tr[i](t)[f].round(2)}", flush=True)
            for i, ev in enumerate(todo):
                while ev and t >= ev[0][0]:
                    _, pick, col, name, arm = ev.pop(0)
                    if name in ("lift", "carry", "lower"):
                        c = ws.cubes() if c is None else c
                        if c[i, COLOURS.index(col), 2] - TABLE_TOP < (0.10 if name != "lower" else 0.07) and col not in note[i]:
                            note[i][col] = f"lost at {name} ({arm} arm, pick {pick})"
        final = ws.cubes()
        for i, d in enumerate(batch[:real]):
            ok = {c: bool(in_bin(final[i, j], d["bins"][c])) for j, c in enumerate(COLOURS)}
            res.append(dict(id=d["source_id"], success=all(ok.values()), cubes=ok, duration_s=round(tr[i].duration, 1),
                            problems={c: note[i].get(c, "held, but landed outside the bin") for c, v in ok.items() if not v}, final=final[i].round(3).tolist()))
            if not all(ok.values()):
                print(f"[replay] {d['source_id']}: {sum(ok.values())}/3 {res[-1]['problems']}", flush=True)
        print(f"[replay] {k + real}/{len(plans)} done, {time.time() - t0:.0f} s", flush=True)
    print(f"[replay] {a.kind} (jitter {a.jitter_mm:g} mm): {sum(r['success'] for r in res)}/{len(res)} full sorts, {sum(sum(r['cubes'].values()) for r in res)}/{3 * len(res)} cubes", flush=True)
    if not a.ids and not a.jitter_mm and a.kind in ("human", "control"):
        (ROOT / f"data/waypoints/sim_check_{a.kind}.json").write_text(json.dumps(res, indent=1))
