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
from gr00t_env import BASE
import numpy as np
import torch
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy

PARTS = dict(left_arm=(0, 7), right_arm=(7, 14), left_hand=(14, 20), right_hand=(20, 26))
ALLOWED = {"image", "joints", "instruction", "seed"}

p = argparse.ArgumentParser()
p.add_argument("--model", default=BASE)
p.add_argument("--port", type=int, default=5555)
p.add_argument("--device", default="cuda")
a = p.parse_args()
policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.GR1, model_path=a.model, device=a.device)
CAMERA = policy.modality_configs["video"].modality_keys[0]


def act(q):
    if set(q) != ALLOWED:
        raise ValueError(f"expected exactly {sorted(ALLOWED)}, got {sorted(q)}")
    img, joints = q["image"], q["joints"]
    n = len(img)
    if img.shape != (n, 256, 256, 3) or img.dtype != np.uint8 or joints.shape != (n, 26):
        raise ValueError(f"wrong shapes {img.shape} {img.dtype} {joints.shape}")
    torch.manual_seed(int(q["seed"]))                    # the same random start for every brain
    state = {k: joints[:, None, i:j].astype(np.float32) for k, (i, j) in PARTS.items()}
    state["waist"] = np.zeros((n, 1, 3), np.float32)     # our robot's waist is fixed; GR00T's answer for it is not used
    out, _ = policy.get_action(dict(video={CAMERA: img[:, None]}, state=state, language={policy.language_key: [[str(q["instruction"])]] * n}))
    return np.concatenate([out[k].reshape(n, 16, j - i) for k, (i, j) in PARTS.items()], -1).astype(np.float32)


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
