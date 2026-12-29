"""Step 5: recorded demos -> LeRobot v2 datasets in GR00T N1.6's own Unitree G1 layout (43 joint positions; 35 command numbers).

  python dataset/to_lerobot.py                    -> data/lerobot/human (brain B)
  python dataset/to_lerobot.py human control      also C's set, with the same number of demos
  python dataset/to_lerobot.py shifted            brain B's second set: our layouts with the cubes moved a little (retarget/shifted_plans.py)
  python dataset/to_lerobot.py wide               its third set: all of the second plus copies with the cubes moved further
"""
import json
import shutil
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from layout import ACTION_PARTS, STATE_PARTS  # noqa: E402
SRC, DST, FPS = ROOT / "data/sim_episodes", ROOT / "data/lerobot", 20
TASK = "sort the three cubes into the bins of the same colour"
names = lambda parts: [f"{k}_{i}" for k, (a, b) in parts.items() for i in range(b - a)]
VIDEO = "observation.images.ego_view"
CAMERA = "ego_view"                                                    # GR00T N1.6's name for the G1's head camera


def successes(kind):
    return sorted(({**r, "file": SRC / k / r["id"]} for k in (("shifted", "wide") if kind == "wide" else (kind,)) for f in (SRC / k).glob("results*.json")
                   for r in json.loads(f.read_text()) if r["success"]), key=lambda r: r["id"])


def build(kind, demos):
    out = DST / kind
    if out.exists():
        shutil.rmtree(out)
    for d in ("meta", "data/chunk-000", f"videos/chunk-000/{VIDEO}"):
        (out / d).mkdir(parents=True)
    eps, start = [], 0
    for i, r in enumerate(demos):
        z = np.load(f"{r['file']}.npz")
        n = len(z["state"])
        cap = cv2.VideoCapture(f"{r['file']}.mp4")
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if frames != n:
            raise ValueError(f"{r['id']}: {frames} video frames but {n} rows")
        if not np.isfinite(z["state"]).all() or not np.isfinite(z["action"]).all():
            raise ValueError(f"{r['id']}: missing numbers")
        pd.DataFrame({"observation.state": list(z["state"].astype(np.float64)), "action": list(z["action"].astype(np.float64)),
                      "timestamp": np.arange(n) / FPS, "annotation.human.task_description": np.zeros(n, int), "task_index": np.zeros(n, int),
                      "annotation.human.validity": np.ones(n, int), "episode_index": np.full(n, i), "index": np.arange(start, start + n),
                      "next.reward": np.r_[np.zeros(n - 1), 1.0], "next.done": np.r_[np.zeros(n - 1, bool), True]}).to_parquet(out / f"data/chunk-000/episode_{i:06d}.parquet")
        shutil.copy(f"{r['file']}.mp4", out / f"videos/chunk-000/{VIDEO}/episode_{i:06d}.mp4")
        eps.append(dict(episode_index=i, tasks=[TASK], length=n, source_id=r["id"], layout_id=r["layout"]))
        start += n
    feat = lambda parts: dict(dtype="float64", shape=[len(names(parts))], names=names(parts))
    info = dict(codebase_version="v2.0", robot_type="G1", total_episodes=len(eps), total_frames=start, total_tasks=2, total_videos=len(eps), total_chunks=1, chunks_size=1000,
                fps=float(FPS), splits=dict(train=f"0:{len(eps)}"), data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                features={VIDEO: dict(dtype="video", shape=[256, 256, 3], names=["height", "width", "channel"],
                                      video_info={"video.fps": float(FPS), "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}),
                          "observation.state": feat(STATE_PARTS), "action": feat(ACTION_PARTS),
                          **{k: dict(dtype="int64", shape=[1]) for k in ("annotation.human.task_description", "annotation.human.validity", "task_index", "episode_index", "index")},
                          "timestamp": dict(dtype="float64", shape=[1]), "next.reward": dict(dtype="float64", shape=[1]), "next.done": dict(dtype="bool", shape=[1])})
    sl = lambda parts: {k: dict(start=a, end=b) for k, (a, b) in parts.items()}
    mod = dict(state=sl(STATE_PARTS), action=sl(ACTION_PARTS), video={CAMERA: dict(original_key=VIDEO)}, annotation={"human.task_description": {}, "human.validity": {}})
    (out / "meta/info.json").write_text(json.dumps(info, indent=2))
    (out / "meta/modality.json").write_text(json.dumps(mod, indent=2))
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    (out / "meta/tasks.jsonl").write_text("".join(json.dumps(dict(task_index=i, task=t)) + "\n" for i, t in enumerate((TASK, "valid"))))
    print(f"{kind}: {len(eps)} demos, {start} frames, {start / FPS / 60:.1f} min, layouts {len({e['layout_id'] for e in eps})}")


if __name__ == "__main__":
    kinds = sys.argv[1:] or ["human"]
    demos = {k: successes(k) for k in kinds}
    n = min(map(len, demos.values()))                                 # with two sets: same number of demos in both
    held_out = {f"L{n:02d}" for n in yaml.safe_load((ROOT / "configs/split.yaml").read_text(encoding="utf8"))["test_clips"]}
    assert not held_out & {r["layout"] for d in demos.values() for r in d}, "a test layout is in the training data"
    for k, d in demos.items():
        build(k, [d[i] for i in np.linspace(0, len(d) - 1, n).round().astype(int)] if k == "human" else d[:n])
