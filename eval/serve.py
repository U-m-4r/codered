"""Runs one GR00T brain and answers the simulator's questions.  GR00T environment; started by eval/run_all.py.

Only a camera picture, the robot's own joint angles and the instruction are accepted. Anything else is refused, so the
simulator cannot pass on hidden information such as cube positions.
"""
import argparse
import io
import sys
import time
from multiprocessing.connection import Listener
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
from gr00t_env import BASE, use_sdpa_on_windows
import numpy as np
import torch
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.model.policy import Gr00tPolicy

PARTS = dict(left_arm=(0, 7), right_arm=(7, 14), left_hand=(14, 20), right_hand=(20, 26))
ALLOWED = {"image", "joints", "instruction", "seed"}

p = argparse.ArgumentParser()
p.add_argument("--model", default=BASE)
p.add_argument("--port", type=int, default=5555)
a = p.parse_args()
cfg = DATA_CONFIG_MAP["fourier_gr1_arms_only"]
policy = Gr00tPolicy(model_path=a.model, embodiment_tag="gr1", modality_config=cfg.modality_config(), modality_transform=cfg.transform(), device="cuda")
use_sdpa_on_windows(policy.model)


def act(q):
    if set(q) != ALLOWED:
        raise ValueError(f"expected exactly {sorted(ALLOWED)}, got {sorted(q)}")
    img, joints = q["image"], q["joints"]
    n = len(img)
    if img.shape != (n, 256, 256, 3) or img.dtype != np.uint8 or joints.shape != (n, 26):
        raise ValueError(f"wrong shapes {img.shape} {img.dtype} {joints.shape}")
    torch.manual_seed(int(q["seed"]))                    # the same random start for every brain
    obs = {"video.ego_view": img[:, None], "annotation.human.action.task_description": np.array([[str(q["instruction"])]] * n)}
    obs.update({f"state.{k}": joints[:, None, i:j].astype(np.float64) for k, (i, j) in PARTS.items()})
    out = policy.get_action(obs)
    return np.concatenate([np.asarray(out[f"action.{k}"]).reshape(n, 16, j - i) for k, (i, j) in PARTS.items()], -1).astype(np.float32)


with Listener(("127.0.0.1", a.port), authkey=b"codered-local") as server:
    print(f"[serve] ready: {a.model}", flush=True)
    with server.accept() as c:
        n, t = 0, 0.0
        while True:
            try:
                raw = c.recv_bytes()
            except EOFError:
                break
            t0, out = time.time(), io.BytesIO()
            try:
                np.savez(out, action=act({k: v for k, v in np.load(io.BytesIO(raw), allow_pickle=False).items()}))
            except Exception as e:
                out = io.BytesIO()
                np.savez(out, error=str(e))
            c.send_bytes(out.getvalue())
            n, t = n + 1, t + time.time() - t0
print(f"[serve] {n} answers, {t / max(n, 1):.2f} s each, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
