"""Step 7: a GR00T brain controls the robot live and is scored.  Isaac environment; started by eval/run_all.py.

Each scene: picture + joint angles -> GR00T -> the next 16 arm and hand positions -> repeat, until all cubes are sorted or time is up.
Writes <out>/episodes.json and one robot's-eye video per scene. Finished groups of scenes are skipped when started again.
"""
import argparse, io, json, sys, time
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser()
p.add_argument("--brain", required=True, help="name for the results")
p.add_argument("--scenes", default="test", choices=["test", "changed", "tuning"])
p.add_argument("--port", type=int, default=5555)
p.add_argument("--out", required=True)
p.add_argument("--copies", type=int)
p.add_argument("--limit", type=int, help="only the first scenes (trial runs)")
p.add_argument("--time_limit", type=float)
add_launcher_args(p)
a = p.parse_args()
a.enable_cameras = True

from multiprocessing.connection import Client
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import yaml
import isaaclab.sim as sim_utils
from layout import COLOURS, GR1_FPS, JOINTS, ROOT, from_gr1, home_arm, to_gr1
sys.path.insert(0, str(ROOT / "eval"))
from scoring import Referee

E = yaml.safe_load((ROOT / "configs/eval.yaml").read_text(encoding="utf8"))
LIMIT, COPIES, PLAN = a.time_limit or E["time_limit_s"], a.copies or E["copies"], E["steps_per_plan"]
scenes = json.loads((ROOT / "data/eval_layouts.json").read_text())["tuning" if a.scenes == "tuning" else "test"][:a.limit]
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
log = OUT / "episodes.json"
results = {r["id"]: r for r in json.loads(log.read_text())} if log.exists() else {}
HZ, EVERY = 120, 120 // GR1_FPS
cfg = sim_utils.SimulationCfg(device=a.device, dt=1 / HZ, render_interval=EVERY)
OPEN = json.loads(next((ROOT / "data/waypoints/human").glob("*.json")).read_text())["hand_joints"]


def ask(link, **q):
    b = io.BytesIO()
    np.savez(b, **q)
    link.send_bytes(b.getvalue())
    r = np.load(io.BytesIO(link.recv_bytes()), allow_pickle=False)
    if "error" in r:
        raise RuntimeError(f"GR00T: {r['error']}")
    return r["action"]


def main():
    import torch
    from scene import CameraSceneCfg, Workspace, change_look
    link = Client(("127.0.0.1", a.port), authkey=b"codered-local")
    ws = Workspace(sim_utils.SimulationContext(cfg), COPIES, CameraSceneCfg)
    cam, t0 = ws.scene["ego"], time.time()
    lim = ws.robot.data.soft_joint_pos_limits.torch[0, ws.ids].cpu().numpy()
    start = {**home_arm("left"), **home_arm("right"), **OPEN["left"]["open"], **OPEN["right"]["open"]}
    q0 = np.tile([start[j] for j in JOINTS], (COPIES, 1))
    root0 = ws.robot.data.root_pos_w.torch[:, 2].cpu().numpy()
    print(f"[evaluate] robot base {'fixed in place' if ws.robot.is_fixed_base else 'free to fall'}", flush=True)
    for k in range(0, len(scenes), COPIES):
        batch = scenes[k:k + COPIES]
        real = len(batch)
        if all(s["id"] in results for s in batch):
            continue
        full = batch + [batch[-1]] * (COPIES - real)
        looks = change_look(ws, [s["seed"] for s in full]) if a.scenes == "changed" else [None] * COPIES
        ws.reset(full, q0)
        for _ in range(8):                                     # cubes and renderer settle
            for i in range(EVERY):
                ws.step(q0, render=i == EVERY - 1)
        ref = [Referee(s["bins"], c, E["done_after_s"]) for s, c in zip(batch, ws.cubes())]
        vids = [imageio.get_writer(OUT / f"{s['id']}.mp4", fps=GR1_FPS, codec="libx264", quality=None, pixelformat="yuv420p", output_params=["-crf", "20"]) for s in batch]
        now, plan, clipped = q0, None, np.zeros(COPIES)
        for f in range(int(LIMIT * GR1_FPS)):
            rgb = cam.data.output["rgb"]
            rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
            for i in range(real):
                if not ref[i].over:
                    vids[i].append_data(rgb[i])
            if f % PLAN == 0:
                plan = ask(link, image=rgb, joints=to_gr1(ws.joints()).astype(np.float32), instruction=E["instruction"], seed=batch[0]["seed"] * 10000 + f)
                if plan.shape != (COPIES, 16, 26) or not np.isfinite(plan).all():
                    raise RuntimeError(f"bad plan from GR00T {plan.shape}")
            want = from_gr1(plan[:, f % PLAN])
            goal = np.clip(want, lim[:, 0], lim[:, 1])
            clipped += (np.abs(goal - want) > 1e-3).any(1)
            for i in range(EVERY):
                ws.step(now + (goal - now) * (i + 1) / EVERY, render=i == EVERY - 1)
            now, xyz = goal, ws.cubes()
            up = ws.robot.data.root_pos_w.torch[:, 2].cpu().numpy() > root0 - 0.25
            for i in range(real):
                ref[i].see((f + 1) / GR1_FPS, xyz[i], bool(up[i]))
            if all(r.over for r in ref):
                break
        for i, s in enumerate(batch):
            vids[i].close()
            results[s["id"]] = dict(id=s["id"], brain=a.brain, scenes=a.scenes, source=s["source"], seed=s["seed"], look=looks[i], **ref[i].result(),
                                    steps_past_joint_limit=int(clipped[i]), final_cubes=np.round(ref[i].final, 3).tolist())
        log.write_text(json.dumps([results[x] for x in sorted(results)], indent=1))
        done = list(results.values())
        print(f"[evaluate] {a.brain}/{a.scenes} {len(done)}/{len(scenes)}  full sorts {sum(r['success'] for r in done)}  cubes {sum(r['correct'] for r in done)}/{3 * len(done)}  {time.time() - t0:.0f} s", flush=True)
    link.close()
    (OUT / "finished").write_text("ok")


with launch_simulation(cfg, a):
    try:
        main()
    except BaseException:
        import traceback
        print("[evaluate] FAILED", traceback.format_exc(), flush=True)
