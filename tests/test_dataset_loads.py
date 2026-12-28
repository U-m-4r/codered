"""GR00T N1.6's own loader on our dataset: shapes, finite values, the instruction, the shared joint ranges, and the training transforms.  GR00T environment."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from gr00t_env import BASE
import gr00t.model  # noqa: F401
from g1_profile import AHEAD, CAMERA, PROFILE, TAG
from gr00t.data.dataset.factory import generate_rel_stats, generate_stats
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
from transformers import AutoProcessor

TASK = "sort the three cubes into the bins of the same colour"
IN = dict(left_leg=6, right_leg=6, waist=3, left_arm=7, right_arm=7, left_hand=7, right_hand=7)
OUT = dict(left_arm=7, right_arm=7, left_hand=7, right_hand=7, waist=3, base_height_command=1, navigate_command=3)
ranges = []
for kind in sys.argv[1:] or ["human"]:
    path = ROOT / "data/lerobot" / kind
    ranges.append([(path / "meta" / f).read_text() for f in ("stats.json", "relative_stats.json")])
    generate_stats(path)                                                  # NVIDIA's own functions must accept our files as complete
    generate_rel_stats(path, TAG)
    assert [json.loads((path / "meta" / f).read_text()) for f in ("stats.json", "relative_stats.json")] == [json.loads(x) for x in ranges[-1]]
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
        for t in (0, *rng.choice(len(e) - AHEAD, 4).tolist(), len(e) - AHEAD):
            s = extract_step_data(e, int(t), PROFILE, TAG)
            img = np.asarray(s.images[CAMERA][0])
            assert img.shape == (256, 256, 3) and img.std() > 10
            assert s.text == TASK, s.text
            assert set(s.states) == set(IN) and set(s.actions) == set(OUT)
            assert all(s.states[k].shape == (1, n) and np.isfinite(s.states[k]).all() for k, n in IN.items())
            assert all(s.actions[k].shape == (AHEAD, n) and np.isfinite(s.actions[k]).all() for k, n in OUT.items())
            x = ds.get_datapoint(e, int(t))
            assert x["state"].shape[-1] == x["action"].shape[-1] == 128 and all(np.isfinite(np.asarray(x[k])).all() for k in ("state", "action"))
            assert int(np.asarray(x["action_mask"]).sum()) == AHEAD * sum(OUT.values())
assert all(r == ranges[0] for r in ranges), "B and C must be scaled the same way: python train/ranges.py"
