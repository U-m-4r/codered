"""Which grip really holds? Every trial runs in its own copy of the workspace, with the cube slightly off its planned place in half of them."""
import argparse, json
from collections import defaultdict
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser(); p.add_argument("--max_envs", type=int, default=64); add_launcher_args(p); a = p.parse_args()
import numpy as np
import isaaclab.sim as sim_utils
from layout import CUBE, ROOT, TABLE_TOP, Trajectory, in_bin
trials = json.loads((ROOT / "tests/out/grip_trials.json").read_text())
jobs = [(t, o) for t in trials for o in ((0, 0), (0.005, 0.005), (-0.005, -0.005))]
cfg = sim_utils.SimulationCfg(device=a.device, dt=1 / 120)
score, why = defaultdict(list), defaultdict(list)
with launch_simulation(cfg, a):
    from scene import Workspace
    sim = sim_utils.SimulationContext(cfg)
    n = min(a.max_envs, len(jobs)); ws = Workspace(sim, n)
    for k in range(0, len(jobs), n):
        batch = jobs[k:k + n]; real = len(batch); batch += [batch[-1]] * (n - real)
        far = dict(green=[0.75, -0.3, TABLE_TOP + CUBE / 2], blue=[0.75, 0.3, TABLE_TOP + CUBE / 2])
        lay = [dict(cubes=dict(red=[t["cube"][0] + o[0], t["cube"][1] + o[1], t["cube"][2]], **far),
                    bins=dict(red=t["bin"], green=[0.8, -0.1, TABLE_TOP], blue=[0.8, 0.1, TABLE_TOP])) for t, o in batch]
        tr = []
        for t, _ in batch:
            other = "right" if t["side"] == "left" else "left"
            flip = {("R" if k2[0] == "L" else "L") + k2[1:]: v for k2, v in t["grips"][t["side"]]["open"].items()}
            tr.append(Trajectory(dict(waypoints=t["waypoints"]), {t["side"]: t["grips"][t["side"]], other: dict(open=flip)}))
        ws.reset(lay, np.stack([x(0) for x in tr]))
        t, held, tc, tl = 0.0, np.zeros(n), tr[0].events[3][0], tr[0].events[5][0]
        while t < tr[0].duration:
            ws.step(np.stack([x(t) for x in tr])); t += ws.dt
            if abs(t - tc) < ws.dt / 2: after_lift = ws.cubes()[:, 0, 2] - TABLE_TOP
            if abs(t - tl) < ws.dt / 2: after_carry = ws.cubes()[:, 0, 2] - TABLE_TOP
        c = ws.cubes()[:, 0]
        for i in range(real):
            tt, o = batch[i]
            score[tt["side"], tt["grip"]].append([after_lift[i] > 0.10, after_carry[i] > 0.10, bool(in_bin(c[i], tt["bin"]))])
        print(f"[grip] {k + real}/{len(jobs)} trials", flush=True)
    G = json.loads((ROOT / "tests/out/grip_shortlist.json").read_text())
    res = sorted([(s, g, len(v), *np.mean(v, 0).round(2).tolist()) for (s, g), v in score.items()], key=lambda r: (r[0], -r[5], -r[4]))
    for r in res: print("[grip]", r[0], "grip", r[1], f"trials {r[2]}  lifted {r[3]:.2f}  carried {r[4]:.2f}  in bin {r[5]:.2f}", "down", G[r[0]][r[1]]["down"], flush=True)
    (ROOT / "tests/out/grip_results.json").write_text(json.dumps(res))
