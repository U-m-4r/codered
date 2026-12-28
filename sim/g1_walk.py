"""G1 stands up, walks to the table with NVIDIA's Agile walking policy, stops and stays balanced.

  sim\\run.ps1 g1_walk.py            -> tests/out/g1/walk.mp4 and a report of where every copy ended up
"""
import argparse
import json
import time
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser()
p.add_argument("--copies", type=int, default=4)
p.add_argument("--seconds", type=float, default=14.0)
add_launcher_args(p)
a = p.parse_args()
a.enable_cameras = True

import cv2
import numpy as np
import isaaclab.sim as sim_utils
from layout import ROOT

OUT = ROOT / "tests/out/g1"
OUT.mkdir(parents=True, exist_ok=True)
cfg = sim_utils.SimulationCfg(device=a.device, dt=1 / 200)


def main():
    from g1_scene import G1, WalkSceneCfg
    sim = sim_utils.SimulationContext(cfg)
    g = G1(sim, a.copies, WalkSceneCfg)
    print("[walk] joints", g.robot.joint_names, flush=True)
    rng = np.random.default_rng(0)
    start = np.column_stack([rng.uniform(-1.6, -1.0, a.copies), rng.uniform(-0.3, 0.3, a.copies), rng.uniform(-0.35, 0.35, a.copies)])
    start[0] = -1.5, 0.2, 0.0
    g.reset(start)
    video, t0, log = cv2.VideoWriter(str(OUT / "walk.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360)), time.time(), []
    for k in range(int(a.seconds * 50)):
        g.walk_to((0.0, 0.0, 0.0))
        g.step(render=k % 2 == 0)
        if k % 2 == 0:
            video.write(g.scene["side"].data.output["rgb"].torch[0, ..., :3].cpu().numpy()[..., ::-1])
        if k % 25 == 0:
            log.append(g.pose())
            print(f"[walk] {k / 50:4.1f} s  x {log[-1][:, 0].round(2)}  y {log[-1][:, 1].round(2)}  yaw {np.degrees(log[-1][:, 3]).round(0)}  height {log[-1][:, 2].round(2)}", flush=True)
    video.release()
    late = np.stack(log[-6:])                                          # the last 3 seconds: does it stand still?
    print("[walk] fell:", (late[..., 2].min(0) < 0.55).tolist(), "| final x,y mm", (late[-1][:, :2] * 1000).round(0).tolist(), "| sway in the last 3 s, mm", (np.ptp(late, 0)[:, :3] * 1000).round(0).tolist(), f"| {time.time() - t0:.0f} s", flush=True)
    (OUT / "walk.json").write_text(json.dumps(np.stack(log).tolist()))


with launch_simulation(cfg, a):
    try:
        main()
    except BaseException:
        import traceback
        print("[walk] FAILED", traceback.format_exc(), flush=True)
