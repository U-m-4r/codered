"""Step 5: recorded demos -> LeRobot v2 datasets in GR00T N1.6's GR1 layout (26 arm and hand joints, then 3 waist joints).

  python dataset/to_lerobot.py            -> data/lerobot/human  and  data/lerobot/control
Both sets get the same number of demos, the same instruction, format and frame rate. Only where the motions came from differs.
"""
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC, DST, FPS = ROOT / "data/sim_episodes", ROOT / "data/lerobot", 20
TASK = "sort the three cubes into the bins of the same colour"
PARTS = dict(left_arm=(0, 7), right_arm=(7, 14), left_hand=(14, 20), right_hand=(20, 26), waist=(26, 29))
WAIST = ["waist_yaw", "waist_pitch", "waist_roll"]                    # fixed on our robot, so always 0
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "wrist_yaw", "wrist_roll", "wrist_pitch"]
HAND = ["pinky", "ring", "middle", "index", "thumb_pitch", "thumb_yaw"]
NAMES = [f"{s}_{n}" for part in (ARM, HAND) for s in ("left", "right") for n in part] + WAIST
VIDEO = "observation.images.ego_view"
CAMERA = "ego_view_bg_crop_pad_res256_freq20"                          # GR00T N1.6's name for the GR1 camera


def with_waist(x):
    return np.hstack([x.astype(np.float64), np.zeros((len(x), len(WAIST)))])


def successes(kind):
    return [r for r in json.loads((SRC / kind / "results.json").read_text()) if r["success"]]


def build(kind, demos):
    out = DST / kind
    if out.exists():
        shutil.rmtree(out)
    for d in ("meta", "data/chunk-000", f"videos/chunk-000/{VIDEO}"):
        (out / d).mkdir(parents=True)
    eps, start = [], 0
    for i, r in enumerate(demos):
        z = np.load(SRC / kind / f"{r['id']}.npz")
        n = len(z["state"])
        cap = cv2.VideoCapture(str(SRC / kind / f"{r['id']}.mp4"))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if frames != n:
            raise ValueError(f"{r['id']}: {frames} video frames but {n} rows")
        if not np.isfinite(z["state"]).all() or not np.isfinite(z["action"]).all():
            raise ValueError(f"{r['id']}: missing numbers")
        pd.DataFrame({"observation.state": list(with_waist(z["state"])), "action": list(with_waist(z["action"])),
                      "timestamp": np.arange(n) / FPS, "annotation.human.action.task_description": np.zeros(n, int), "task_index": np.zeros(n, int),
                      "annotation.human.validity": np.ones(n, int), "episode_index": np.full(n, i), "index": np.arange(start, start + n),
                      "next.reward": np.r_[np.zeros(n - 1), 1.0], "next.done": np.r_[np.zeros(n - 1, bool), True]}).to_parquet(out / f"data/chunk-000/episode_{i:06d}.parquet")
        shutil.copy(SRC / kind / f"{r['id']}.mp4", out / f"videos/chunk-000/{VIDEO}/episode_{i:06d}.mp4")
        eps.append(dict(episode_index=i, tasks=[TASK], length=n, source_id=r["id"], layout_id=r["layout"]))
        start += n
    feat = lambda names: dict(dtype="float64", shape=[len(NAMES)], names=names)
    info = dict(codebase_version="v2.0", robot_type="GR1", total_episodes=len(eps), total_frames=start, total_tasks=2, total_videos=len(eps), total_chunks=1, chunks_size=1000,
                fps=float(FPS), splits=dict(train=f"0:{len(eps)}"), data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                features={VIDEO: dict(dtype="video", shape=[256, 256, 3], names=["height", "width", "channel"],
                                      video_info={"video.fps": float(FPS), "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}),
                          "observation.state": feat(NAMES), "action": feat(NAMES),
                          **{k: dict(dtype="int64", shape=[1]) for k in ("annotation.human.action.task_description", "annotation.human.validity", "task_index", "episode_index", "index")},
                          "timestamp": dict(dtype="float64", shape=[1]), "next.reward": dict(dtype="float64", shape=[1]), "next.done": dict(dtype="bool", shape=[1])})
    sl = {k: dict(start=a, end=b) for k, (a, b) in PARTS.items()}
    mod = dict(state=sl, action=sl, video={CAMERA: dict(original_key=VIDEO)}, annotation={"human.action.task_description": {}, "human.validity": {}})
    (out / "meta/info.json").write_text(json.dumps(info, indent=2))
    (out / "meta/modality.json").write_text(json.dumps(mod, indent=2))
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    (out / "meta/tasks.jsonl").write_text("".join(json.dumps(dict(task_index=i, task=t)) + "\n" for i, t in enumerate((TASK, "valid"))))
    print(f"{kind}: {len(eps)} demos, {start} frames, {start / FPS / 60:.1f} min, layouts {len({e['layout_id'] for e in eps})}")


if __name__ == "__main__":
    B, C = successes("human"), successes("control")
    n = min(len(B), len(C))
    held_out = {f"L{n:02d}" for n in yaml.safe_load((ROOT / "configs/split.yaml").read_text(encoding="utf8"))["test_clips"]}
    assert not held_out & {r["layout"] for r in B + C}, "a test layout is in the training data"
    build("human", B[:n] if n == len(B) else [B[i] for i in np.linspace(0, len(B) - 1, n).round().astype(int)])
    build("control", C[:n])
