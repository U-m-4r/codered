"""G1 walks to the table with NVIDIA's Agile policy, stops in its place and stays balanced. Physics only; compares ways of approaching.

  sim\\run.ps1 g1_walk.py --copies 48
"""
import argparse
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser()
p.add_argument("--copies", type=int, default=48)
p.add_argument("--seconds", type=float, default=12.0)
add_launcher_args(p)
a = p.parse_args()

import numpy as np
import isaaclab.sim as sim_utils
from layout import JOINTS, PHYSICS_HZ, Trajectory, arrivals, load
cfg = sim_utils.SimulationCfg(device=a.device, dt=1 / PHYSICS_HZ)


def main():
    from scene import POLICY_EVERY, Workspace
    n, far = a.copies, dict(cubes={c: [1.2, .2 * i, .03] for i, c in enumerate(("red", "green", "blue"))}, bins={c: [1.5, .2 * i, 0] for i, c in enumerate(("red", "green", "blue"))})
    ws, q0 = Workspace(sim_utils.SimulationContext(cfg), n), Trajectory(load("human")[0])(0)
    arms = np.tile(q0, (n, 1))
    way = np.arange(n) % 4                                              # 0: as is, 1: arms down as NVIDIA's default, 2: no table in the way, 3: arms down and no table
    plain = np.zeros(len(JOINTS))
    arms[way % 2 == 1] = plain
    start = arrivals([f"walk{i // 4}" for i in range(n)])
    shift = np.where(way >= 2, -1.0, 0.0)                               # these copies stop a metre before the table
    start[:, 0] += shift
    ws.reset([far] * n, arms, start)
    log = []
    for k in range(int(a.seconds * PHYSICS_HZ)):
        if k % POLICY_EVERY == 0:
            ws.walk_to((shift, 0.0, 0.0))
        ws.step(arms)
        if k % PHYSICS_HZ == PHYSICS_HZ - 1:
            q = ws.pose()
            q[:, 0] -= shift
            log.append(q)
            print(f"[walk] {k // PHYSICS_HZ + 1:2d} s  x mm", (q[:8, 0] * 1000).round().astype(int).tolist(), "yaw", (q[:8, 3] * 57.3).round().astype(int).tolist(), flush=True)
    L = np.stack(log)
    for w, name in enumerate(("waiting pose, table", "arms default, table", "waiting pose, free", "arms default, free")):
        m = L[:, way == w]
        up = m[-1, :, 2] > 0.55
        print(f"[walk] {name}: fell {(~up).sum()}/{len(up)}; stopped at x {(m[-1, up, 0] * 1000).round().astype(int).tolist()} y {(m[-1, up, 1] * 1000).round().astype(int).tolist()} yaw {(m[-1, up, 3] * 57.3).round(1).tolist()}", flush=True)


with launch_simulation(cfg, a):
    try:
        main()
    except BaseException:
        import traceback
        print("[walk] FAILED", traceback.format_exc(), flush=True)
