"""Hold planned arm poses in free space and see where the body stops the arm."""
import argparse, json
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser(); add_launcher_args(p); a = p.parse_args()
import numpy as np
import isaaclab.sim as sim_utils
from layout import ARM, JOINTS, ROOT, home_arm, load
P = []
for d in load("human") + load("control"):
    for w in d["waypoints"]:
        if w["name"] in ("pre_grasp", "lift", "lower", "grasp"): P.append((w["arm"], [w["joints"][f"{w['arm']}_{x}_joint"] for x in ARM]))
rng = np.random.default_rng(0); P = [P[i] for i in rng.choice(len(P), 512, replace=False)]
base = {**home_arm("left"), **home_arm("right")}
cfg = sim_utils.SimulationCfg(device=a.device, dt=1 / 120); out = []
with launch_simulation(cfg, a):
    try:
        from scene import Workspace
        ws = Workspace(sim_utils.SimulationContext(cfg), 64)
        away = dict(cubes={c: [1.2, .2 * i, .03] for i, c in enumerate(("red", "green", "blue"))}, bins={c: [1.5, .2 * i, 0] for i, c in enumerate(("red", "green", "blue"))})
        for k in range(0, 512, 64):
            Q = []
            for arm, v in P[k:k + 64]:
                q = dict(base); q.update({f"{arm}_{x}_joint": u for x, u in zip(ARM, v)}); Q.append([q.get(j, 0.0) for j in JOINTS])
            Q = np.array(Q); q0 = np.tile([base.get(j, 0.0) for j in JOINTS], (64, 1)); ws.reset([away] * 64, q0)
            for i in range(240): ws.step(q0 + (Q - q0) * min(1, i / 150))
            e = ws.joints()
            for i, (arm, v) in enumerate(P[k:k + 64]):
                s = slice(0, 7) if arm == "left" else slice(7, 14); out.append(dict(arm=arm, want=v, got=e[i, s].tolist()))
        json.dump(out, open(ROOT / "tests/out/shoulder.json", "w"))
        g = 1
        for arm, s in (("left", 1), ("right", -1)):
            X = [o for o in out if o["arm"] == arm]; W = np.array([o["want"] for o in X]); E = np.degrees(np.array([o["got"] for o in X]) - W)
            bad = np.abs(E).max(1) > 2
            print(f"[probe] {arm}: {bad.sum()}/{len(X)} blocked; worst joint error {np.abs(E).max(0).round(1)}", flush=True)
            r = np.degrees(W[:, 1]) * s
            for lo in range(-35, 40, 5):
                m = (r >= lo) & (r < lo + 5)
                if m.any(): print(f"[probe]   outward roll wanted {lo:+d}..{lo + 5:+d} deg: {bad[m].sum()}/{m.sum()} blocked, reached {np.degrees(np.array([o['got'][1] for o in X])[m] * s).min():.0f}..{np.degrees(np.array([o['got'][1] for o in X])[m] * s).max():.0f}", flush=True)

    except BaseException:
        import traceback; print('[probe]', traceback.format_exc(), flush=True)
