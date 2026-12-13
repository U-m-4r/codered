"""Step 4: the robot acts out the plans in front of its own camera. One video + one array file per demo.

  sim\\run.ps1 record.py --kind human --max_envs 4
Saves every attempt's result to data/sim_episodes/<kind>/results.json and only successful sorts as <id>.mp4 + <id>.npz.
npz: state (T,26) measured joints, action (T,26) commanded joints one frame ahead, both in GR00T's GR1 layout; plus cube positions for checking only.
Already recorded demos are skipped, so an interrupted run can simply be started again.
"""
import argparse, json, time
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser()
p.add_argument("--kind", default="human", choices=["human", "control"])
p.add_argument("--ids", nargs="*")
p.add_argument("--max_envs", type=int, default=4)
p.add_argument("--limit", type=int)
p.add_argument("--out", default=None)
add_launcher_args(p)
a = p.parse_args()
a.enable_cameras = True

from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import isaaclab.sim as sim_utils
from layout import COLOURS, GR1_FPS, ROOT, Trajectory, in_bin, load, to_gr1

OUT = Path(a.out) if a.out else ROOT / "data/sim_episodes" / a.kind
OUT.mkdir(parents=True, exist_ok=True)
log = OUT / "results.json"
results = {r["id"]: r for r in json.loads(log.read_text())} if log.exists() else {}
plans = [d for d in load(a.kind) if (not a.ids or d["source_id"] in a.ids) and d["source_id"] not in results][:a.limit]
assert all(d["split"] == "train" for d in plans), "test layouts must never be recorded"
HZ, EVERY = 120, 120 // GR1_FPS
cfg = sim_utils.SimulationCfg(device=a.device, dt=1 / HZ, render_interval=EVERY)


def main():
    import torch
    from scene import CameraSceneCfg, Workspace
    n = min(a.max_envs, len(plans))
    ws, t0 = Workspace(sim_utils.SimulationContext(cfg), n, CameraSceneCfg), time.time()
    cam = ws.scene["ego"]
    for k in range(0, len(plans), n):
        batch = plans[k:k + n]
        real = len(batch)
        batch = batch + [batch[-1]] * (n - real)
        tr = [Trajectory(d) for d in batch]
        q0 = np.stack([x(0) for x in tr])
        ws.reset(batch, q0)
        for _ in range(4):                                     # let the renderer and the cubes settle
            for i in range(EVERY):
                ws.step(q0, render=i == EVERY - 1)
        vids = [imageio.get_writer(OUT / f"{d['source_id']}.part.mp4", fps=GR1_FPS, codec="libx264", quality=None, pixelformat="yuv420p", output_params=["-crf", "16", "-g", "2"]) for d in batch[:real]]
        S, A, C, frames = [], [], [], int(max(x.duration for x in tr) * GR1_FPS)
        for f in range(frames):
            rgb = cam.data.output["rgb"]
            rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
            for i in range(real):
                if f < tr[i].duration * GR1_FPS:
                    vids[i].append_data(rgb[i])
            S.append(to_gr1(ws.joints()))
            A.append(to_gr1(np.stack([x((f + 1) / GR1_FPS) for x in tr])))
            C.append(ws.cubes())
            for i in range(EVERY):
                ws.step(np.stack([x(f / GR1_FPS + (i + 1) / HZ) for x in tr]), render=i == EVERY - 1)
        final = ws.cubes()
        for i, d in enumerate(batch[:real]):
            vids[i].close()
            ok = {c: bool(in_bin(final[i, j], d["bins"][c])) for j, c in enumerate(COLOURS)}
            T, part, done = int(np.ceil(tr[i].duration * GR1_FPS)), OUT / f"{d['source_id']}.part.mp4", all(ok.values())
            T = min(T, frames)
            if done:
                part.replace(OUT / f"{d['source_id']}.mp4")
                np.savez_compressed(OUT / f"{d['source_id']}.npz", state=np.array(S)[:T, i].astype(np.float32), action=np.array(A)[:T, i].astype(np.float32), cubes=np.array(C)[:T, i].astype(np.float32))
            else:
                part.unlink()
            results[d["source_id"]] = dict(id=d["source_id"], layout=d["layout_id"], success=done, cubes=ok, frames=T, retarget_config=d["retarget_config"])
        log.write_text(json.dumps([results[x] for x in sorted(results)], indent=1))
        print(f"[record] {k + real}/{len(plans)}  successes so far {sum(r['success'] for r in results.values())}/{len(results)}  {time.time() - t0:.0f} s", flush=True)


with launch_simulation(cfg, a):
    try:
        main()
    except BaseException:
        import traceback
        print("[record] FAILED", traceback.format_exc(), flush=True)
