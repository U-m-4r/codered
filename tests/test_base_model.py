"""Is a real, full-size GR00T N1.6 wired up correctly?  GR00T environment, about a minute on a GPU with 6 GB or more.

  python tests/test_base_model.py                                        the untrained model, on NVIDIA's own demos (their GR1 robot: the only one it can do untrained)
  python tests/test_base_model.py --model CHECKPOINT --data data/lerobot/human     a trained one: does it use the camera?

It measures the model's own training error (0 = perfect) on moments whose right answer is known, then again with one input spoilt.
Untrained: passes if the arm error is small, and far larger when the model is told it is another robot.
Trained: passes if the arm error gets clearly larger when the pictures are black or from another moment."""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from gr00t_env import BASE, GR00T
import gr00t.model  # noqa: F401
import json
import g1_profile
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.utils import parse_modality_configs
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.types import MessageType
import gr00t.policy.gr00t_policy as gp
from transformers.feature_extraction_utils import BatchFeature

DEMOS, MOMENTS, REPEATS = 5, 8, 5
OTHER = [3, 4, 5, 6, 7, 0, 1, 2]                                       # which moment of the same demo replaces which
OTHER_ROBOT = 8                                                        # Unitree G1 in NVIDIA's list


def gpu(d):
    return BatchFeature({k: v.cuda() if torch.is_tensor(v) else [x.cuda() for x in v] if isinstance(v, list) else v for k, v in d.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=BASE)
    p.add_argument("--data", type=Path, default=GR00T / "demo_data/gr1.PickNPlace")
    a = p.parse_args()
    TAG, PROFILE = g1_profile.TAG, g1_profile.PROFILE
    if a.model == BASE:
        TAG = EmbodimentTag.GR1
        PROFILE = MODALITY_CONFIGS[TAG.value] = parse_modality_configs(json.loads((Path(BASE) / "processor_config.json").read_text())["processor_kwargs"]["modality_configs"])[TAG.value]
    load = gp.AutoModel.from_pretrained
    gp.AutoModel.from_pretrained = lambda d: load(d, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)      # half the memory while loading; NVIDIA's code converts to this anyway
    policy = gp.Gr00tPolicy(embodiment_tag=TAG, model_path=a.model, device="cpu")
    see, act = policy.model.backbone, policy.model.action_head
    act.state_dropout_prob = 0
    act.beta_dist = torch.distributions.Beta(torch.tensor(float(act.config.noise_beta_alpha)), torch.tensor(float(act.config.noise_beta_beta)))    # its random numbers do not exist in half precision

    demos = LeRobotEpisodeLoader(a.data, PROFILE, video_backend="decord")
    batches = []
    for i in range(min(DEMOS, len(demos.episodes_metadata))):
        e, group = demos[i], []
        for t in np.linspace(10, len(e) - 30, MOMENTS).astype(int):
            s = extract_step_data(e, int(t), PROFILE, TAG)
            s.text = demos.episodes_metadata[i]["tasks"][0]            # NVIDIA's second entry is only the tag "valid"
            group.append(policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": s}]))
        batches.append(gp._rec_to_dtype(policy.collate_fn(group), torch.bfloat16)["inputs"])

    def look(change):                                                  # first half of the model: pictures and words
        out = []
        for b in batches:
            px = b["pixel_values"]
            px = [x * 0 - 1 for x in px] if change == "black" else [px[j] for j in OTHER] if change == "moved" else px
            with torch.inference_mode():
                out.append({k: v.cpu() for k, v in see(gpu(see.prepare_input({**b, "pixel_values": px}))).items()})
        return out

    def error(seen, robot=None):                                       # second half: the moves. Same random numbers every time
        r = []
        for seed in range(REPEATS):
            for i, (f, b) in enumerate(zip(seen, batches)):
                b = dict(b)
                if robot is not None:
                    b["embodiment_id"] = b["embodiment_id"] * 0 + robot
                torch.manual_seed(seed * 100 + i)
                with torch.inference_mode():
                    r.append(float(act(gpu(f), gpu(act.prepare_input(b)))["action_loss"].float()[:, :16, :14].mean()))        # 16 moves ahead, 14 arm joints
        return float(np.mean(r))

    assert PROFILE["action"].modality_keys[:2] == ["left_arm", "right_arm"]
    see.cuda()                                                         # one half on the GPU at a time, so that 6 GB is enough
    seen = {c: look(c) for c in ("right", "black", "moved")}
    see.cpu()
    torch.cuda.empty_cache()
    act.cuda()
    e = {c: error(f) for c, f in seen.items()}
    e["robot"] = error(seen["right"], OTHER_ROBOT)
    print(f"[base] arm error {e['right']:.4f} | black pictures {e['black']:.4f} | pictures of another moment {e['moved']:.4f} | told it is another robot {e['robot']:.4f}")
    if a.model == BASE:
        sys.exit(0 if e["right"] < 0.1 and e["robot"] > 5 * e["right"] else "STOP: the model is not wired up correctly")
    sys.exit(0 if min(e["black"], e["moved"]) > 1.2 * e["right"] else "STOP: the trained model does not use its camera")


if __name__ == "__main__":
    main()
