"""How many centimetres off are a trained brain's hands on recorded moments?  GR00T environment, about a minute.

  python tests/hand_error.py --model CHECKPOINT --data data/lerobot/human [--demos 6] [--unseen FOLDER]
Goes through the same calls as eval/serve.py (picture + joints in, joint angles out), then compares where the wrists would be.
--unseen: a folder of recordings (<id>.mp4 + <id>.npz) the brain was not trained on."""
import argparse, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
for d in ("train", "sim", "retarget"):
    sys.path.insert(0, str(ROOT / d))
from gr00t_env import BASE  # noqa: F401
import torch, cv2
import pandas as pd
from g1_profile import AHEAD, TAG
from gr00t.policy.gr00t_policy import Gr00tPolicy
from layout import ACTION_PARTS, STATE_PARTS, from_action
from steady import Steady

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", type=Path, default=ROOT / "data/lerobot/human")
p.add_argument("--unseen", type=Path)
p.add_argument("--demos", type=int, default=6)
a = p.parse_args()
policy = Gr00tPolicy(embodiment_tag=TAG, model_path=a.model, device="cuda")
cam, arms = policy.modality_configs["video"].modality_keys[0], Steady(1).arms


def pictures(f, want):
    v, out = cv2.VideoCapture(str(f)), {}
    for i in range(max(want) + 1):
        ok, x = v.read()
        if i in want:
            out[i] = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    return np.stack([out[i] for i in want])


def demos():
    if a.unseen:
        fs = sorted(a.unseen.glob("*.npz"))
        for f in [fs[i] for i in np.linspace(0, len(fs) - 1, min(a.demos, len(fs))).astype(int)]:
            z = np.load(f)
            yield f.stem, z["state"], z["action"], f.with_suffix(".mp4")
    else:
        fs = sorted((a.data / "data/chunk-000").glob("*.parquet"))
        for f in [fs[i] for i in np.linspace(0, len(fs) - 1, a.demos).astype(int)]:
            t = pd.read_parquet(f)
            yield f.stem, np.stack(t["observation.state"]), np.stack(t["action"]), a.data / f"videos/chunk-000/observation.images.ego_view/{f.stem}.mp4"


def wrists(act):
    q = from_action(act)
    return np.stack([x.fk(q[:, x.ids])[0][:, :3, 3] for x in arms], 1)


E, F, near, J = [], [], [], []
for name, S, A, video in demos():
    ts = np.linspace(0, len(S) - AHEAD - 1, 16).astype(int).tolist()
    img, st = pictures(video, ts), S[ts].astype(np.float32)
    torch.manual_seed(0)
    out, _ = policy.get_action(dict(video={cam: img[:, None]}, state={k: st[:, None, i:j] for k, (i, j) in STATE_PARTS.items()},
                                    language={policy.language_key: [["sort the three cubes into the bins of the same colour"]] * len(ts)}))
    out = np.concatenate([out[k].reshape(len(ts), AHEAD, j - i) for k, (i, j) in ACTION_PARTS.items()], -1)
    true = np.stack([A[t:t + AHEAD] for t in ts])
    J.append(np.abs(out - true)[:, :16, :14].mean((0, 1)))
    d = np.stack([np.linalg.norm(wrists(o) - wrists(x), axis=-1) for o, x in zip(out, true)]).max(-1) * 100          # (moments, 30), the worse hand, cm
    move = np.stack([np.linalg.norm(wrists(x) - wrists(x[:1]), axis=-1) for x in true]).max(-1) * 100
    E.append(d); F.append(move)
    print(f"{name}: hand off by {d[:, 0].mean():.1f} cm at once, {d[:, 7].mean():.1f} after 0.4 s, {d[:, 15].mean():.1f} after 0.8 s (worst {d[:, 15].max():.1f}); the hand itself moves {move[:, 15].mean():.1f} cm")
E = np.concatenate(E)
print(f"ALL: median {np.median(E[:, 0]):.2f} / {np.median(E[:, 15]):.2f} cm, 90 % {np.quantile(E[:, 0], .9):.2f} / {np.quantile(E[:, 15], .9):.2f} cm (at once / after 0.8 s)")
print("joints (rad)", np.mean(J, 0).round(3).tolist())
