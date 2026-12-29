"""Step 4: the robot acts out the plans in front of its own camera. One video + one array file per demo.

  sim\\run.ps1 record.py --kind human --max_envs 4
Saves every attempt's result to data/sim_episodes/<kind>/results.json and only successful sorts as <id>.mp4 + <id>.npz.
The robot first walks to the table (NVIDIA's Agile policy); the recording starts when it has arrived.
npz: state (T,43) measured joints, action (T,35) commands one frame ahead, both in GR00T N1.6's G1 layout and as if the body stood still
(Workspace.as_planned); plus cube positions for checking only. --show adds a view from beside the table and keeps failed attempts too.
Brain B's later sets (--kind shifted, --kind wide): the still moments at the start and end are left out, and in every copy with an odd number the arms are
nudged off the plan while they travel (Shake). The recorded commands stay the plan's, so these demos show how to get back on course.
Already recorded demos are skipped, so an interrupted run can simply be started again.
"""
import argparse, json, time
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser()
p.add_argument("--kind", default="human", choices=["human", "control", "shifted", "wide"])
p.add_argument("--part", default="0/1", help="i/n: record only every n-th demo, starting at i, to run n recorders side by side")
p.add_argument("--ids", nargs="*")
p.add_argument("--max_envs", type=int, default=4)
p.add_argument("--limit", type=int)
p.add_argument("--out", default=None)
p.add_argument("--show", action="store_true")
add_launcher_args(p)
a = p.parse_args()
a.enable_cameras = True

from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import isaaclab.sim as sim_utils
from layout import COLOURS, FPS, PHYSICS_HZ, ROOT, Trajectory, arrivals, in_bin, load, to_action, to_state

OUT = Path(a.out) if a.out else ROOT / "data/sim_episodes" / a.kind
OUT.mkdir(parents=True, exist_ok=True)
PART, PARTS = map(int, a.part.split("/"))
log = OUT / ("results.json" if PARTS == 1 else f"results_{PART}.json")
results = {r["id"]: r for r in json.loads(log.read_text())} if log.exists() else {}
plans = [d for d in load(a.kind) if not a.ids or d["source_id"] in a.ids][PART::PARTS]
plans = [d for d in plans if d["source_id"] not in results][:a.limit]
assert all(d["split"] == "train" for d in plans), "test layouts must never be recorded"
HZ, EVERY = PHYSICS_HZ, PHYSICS_HZ // FPS
cfg = sim_utils.SimulationCfg(device=a.device, dt=1 / HZ, render_interval=EVERY)


TRIM = a.kind in ("shifted", "wide")
START, END = (0.4, 0.65) if TRIM else (-1.0, 0.0)          # seconds of a plan left out at its start (0.5 s still) and end (0.7 s still)


class Shake:
    """Slow, small nudges of the 14 arm joints, none while a hand is at a cube or a bin."""
    QUIET = ("descend", "grasp", "close", "raise", "lower", "release")

    def __init__(self, ids, plans, size=0.03):
        self.t = [np.r_[0.0, 0.5, [e[0] for e in x.events], x.duration] for x in plans]
        self.on = [np.r_[0.0, 0.0, [float(e[3] not in self.QUIET) for e in x.events], 0.0] * (int(i[-2:]) % 2) for i, x in zip(ids, plans)]
        import zlib
        r = [np.random.default_rng(zlib.crc32(i.encode())) for i in ids]
        self.w, self.p = (np.stack([g.uniform(*b, (2, 14)) for g in r]) for b in ((0.9, 2.5), (0, 2 * np.pi)))        # rad/s, rad
        self.size = size

    def __call__(self, t):
        out = np.zeros((len(t), 31))
        out[:, 3:17] = self.size * np.sin(self.w * t[:, None, None] + self.p).sum(1) * np.array([np.interp(x, a, b) for x, a, b in zip(t, self.t, self.on)])[:, None]
        return out


def main():
    import torch
    from scene import CameraSceneCfg, ShowSceneCfg, Workspace
    n = min(a.max_envs, len(plans))
    ws, t0 = Workspace(sim_utils.SimulationContext(cfg), n, ShowSceneCfg if a.show else CameraSceneCfg), time.time()
    cam = ws.scene["ego"]
    if a.visualizer:                                            # --visualizer kit: watch it happen in the Isaac Sim window
        o = ws.origins.cpu().numpy()
        ws.sim.set_camera_view((o.mean(0) + [6.5, 4.5, 4.2]).tolist() if n > 4 else (o[0] + [2.1, 1.5, 2.0]).tolist(), (o.mean(0) + [0, 0, 0.6] if n > 4 else o[0] + [0.2, 0, 0.9]).tolist())
    for k in range(0, len(plans), n):
        batch = plans[k:k + n]
        real = len(batch)
        batch = batch + [batch[-1]] * (n - real)
        tr = [Trajectory(d) for d in batch]
        q0 = np.stack([x(0) for x in tr])
        ws.reset(batch, q0, arrivals([d["source_id"] for d in batch]))
        ws.walk_in(q0)
        for _ in range(4):                                     # let the renderer catch up
            for i in range(EVERY):
                ws.follow(q0, render=i == EVERY - 1)
        vids = [imageio.get_writer(OUT / f"{d['source_id']}.part.mp4", fps=FPS, codec="libx264", quality=None, pixelformat="yuv420p", output_params=["-crf", "16", "-g", "2", "-threads", "1", "-filter_threads", "1"]) for d in batch[:real]]
        ws.start(tr)
        ws.shake = Shake([d["source_id"] for d in batch], tr) if a.kind in ("shifted", "wide") else None
        S, A, C, M = [], [], [], []                               # M: which frames belong to each demo; a plan may wait for its hand (Workspace.play)
        for f in range(int(1.6 * max(x.duration for x in tr) * FPS)):
            on = ws.playing()
            if not on[:real].any():
                break
            on = on & (ws.t >= START) & (ws.t < ws.ends - END)
            M.append(on)
            if f % 100 == 0:
                print(f"[record]   group {k // n + 1}: {f / FPS:.0f} s recorded by {real} robots, {time.time() - t0:.0f} s", flush=True)
            rgb = cam.data.output["rgb"]
            rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
            if a.show:                                          # own eyes on the left, beside the table on the right
                side = ws.scene["side"].data.output["rgb"].torch[..., :3].to(torch.uint8).cpu().numpy()
                rgb = np.concatenate([np.pad(rgb, ((0, 0), (0, 480 - 256), (0, 0), (0, 0))), side], 2)
            for i in range(real):
                if on[i]:
                    vids[i].append_data(rgb[i])
            S.append(to_state(ws.legs_now(), ws.as_planned()))
            C.append(ws.cubes())
            for i in range(EVERY):
                ws.play(render=i == EVERY - 1)
            A.append(to_action(ws.q_plan))                        # where the plan has got to one frame later
        final, up, ended, ws.shake = ws.cubes(), ws.pose()[:, 2] > 0.55, ~ws.playing(), None
        for i, d in enumerate(batch[:real]):
            vids[i].close()
            ok = {c: bool(in_bin(final[i, j], d["bins"][c])) for j, c in enumerate(COLOURS)}
            m = np.array(M)[:, i]
            t, part, good = int(m.sum()), OUT / f"{d['source_id']}.part.mp4", bool(all(ok.values()) and up[i] and ended[i])
            done = good or a.show
            if done:
                part.replace(OUT / f"{d['source_id']}.mp4")
                np.savez_compressed(OUT / f"{d['source_id']}.npz", state=np.array(S)[m, i].astype(np.float32), action=np.array(A)[m, i].astype(np.float32), cubes=np.array(C)[m, i].astype(np.float32))
            else:
                part.unlink()
            results[d["source_id"]] = dict(id=d["source_id"], layout=d["layout_id"], success=good, cubes=ok, frames=t, retarget_config=d["retarget_config"])
        log.write_text(json.dumps([results[x] for x in sorted(results)], indent=1))
        print(f"[record] {k + real}/{len(plans)}  successes so far {sum(r['success'] for r in results.values())}/{len(results)}  {time.time() - t0:.0f} s", flush=True)


with launch_simulation(cfg, a):
    try:
        main()
    except BaseException:
        import traceback
        print("[record] FAILED", traceback.format_exc(), flush=True)
