"""GR00T N1.6's own loader on both datasets: shapes, finite values, the instruction, NVIDIA's joint ranges, and the training transforms.  GR00T environment."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from gr00t_env import BASE
import gr00t.model  # noqa: F401
from gr1_profile import CAMERA, PROFILE, TAG
from gr00t.data.dataset.factory import generate_rel_stats, generate_stats
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
from transformers import AutoProcessor

TASK = "sort the three cubes into the bins of the same colour"
SIZES = dict(left_arm=7, right_arm=7, left_hand=6, right_hand=6, waist=3)
RANGE = json.loads((Path(BASE) / "statistics.json").read_text())["gr1"]
for kind in ("human", "control"):
    path = ROOT / "data/lerobot" / kind
    generate_stats(path)
    generate_rel_stats(path, TAG)
    ds = ShardedSingleStepDataset(path, TAG, PROFILE, video_backend="decord")
    processor = AutoProcessor.from_pretrained(BASE, modality_configs={TAG.value: PROFILE})
    processor.set_statistics({TAG.value: ds.get_dataset_statistics()})
    processor.train()
    ds.set_processor(processor)
    eps = ds.episode_loader
    print(f"[data] {kind}: {len(eps)} episodes, {sum(eps.episode_lengths)} steps")
    rng = np.random.default_rng(0)
    for i in {0, len(eps) - 1, *rng.choice(len(eps), 4).tolist()}:
        e = eps[i]
        assert len(e) == eps.episode_lengths[i], f"{kind} demo {i}: {len(e)} rows"
        for t in (0, *rng.choice(len(e) - 16, 4).tolist(), len(e) - 16):
            s = extract_step_data(e, int(t), PROFILE, TAG)
            img = np.asarray(s.images[CAMERA][0])
            assert img.shape == (256, 256, 3) and img.std() > 10
            assert s.text == TASK, s.text
            for k, n in SIZES.items():
                assert s.states[k].shape == (1, n) and s.actions[k].shape == (16, n) and np.isfinite(s.states[k]).all() and np.isfinite(s.actions[k]).all()
            x = ds.get_datapoint(e, int(t))
            assert x["state"].shape[-1] == x["action"].shape[-1] == 128 and all(np.isfinite(np.asarray(x[k])).all() for k in ("state", "action"))
            assert int(np.asarray(x["action_mask"]).sum()) == 16 * sum(SIZES.values())
    # GR00T cuts off movements outside the range it was pretrained with. None of ours may be cut.
    ours = json.loads((path / "meta/relative_stats.json").read_text())
    for k, r in RANGE["relative_action"].items():
        over = max((np.array(r["min"]) - ours[k]["min"]).max(), (np.array(ours[k]["max"]) - r["max"]).max())
        print(f"    {k}: closest to NVIDIA's limits {-over:.2f} rad")
        assert over <= 0, f"{kind} {k}: {over:.3f} rad outside the range of the pretrained model"
