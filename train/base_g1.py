"""Brain A for the G1: NVIDIA's untrained weights, unchanged, plus the joint ranges that B and C use.  GR00T environment.

  python train/base_g1.py        -> outputs/base/checkpoint-0
NVIDIA's model file has no G1 ranges, so without them it cannot answer for this robot at all. Nothing is trained here.
"""
import argparse
import os
import shutil
from pathlib import Path

from g1_profile import BASE, PROFILE, TAG
import gr00t.model  # noqa: F401
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--base", type=Path, default=Path(BASE))
p.add_argument("--out", type=Path, default=ROOT / "outputs/base/checkpoint-0")
a = p.parse_args()
shutil.rmtree(a.out, ignore_errors=True)
a.out.mkdir(parents=True)
for f in a.base.iterdir():
    if f.is_file() and (f.suffix == ".safetensors" or f.name in ("config.json", "model.safetensors.index.json")):
        try:
            os.link(f.resolve(), a.out / f.name)                       # same file, no second copy of 6.6 GB
        except OSError:
            shutil.copy(f, a.out / f.name)
processor = AutoProcessor.from_pretrained(a.base, modality_configs={TAG.value: PROFILE})
processor.set_statistics({TAG.value: ShardedSingleStepDataset(ROOT / "data/lerobot/human", TAG, PROFILE, video_backend="decord").get_dataset_statistics()})
processor.save_pretrained(a.out)
print(f"[base] {a.out}: {sorted(f.name for f in a.out.iterdir())}")
