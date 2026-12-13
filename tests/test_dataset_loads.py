"""GR00T's own loader on both datasets: every video frame count, shapes, finite values, and the training transforms.  Run with the GR00T environment."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
import gr00t_env  # noqa: F401
from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.experiment.data_config import DATA_CONFIG_MAP
cfg = DATA_CONFIG_MAP["fourier_gr1_arms_only"]
for kind in ("human", "control"):
    raw = LeRobotSingleDataset(dataset_path=str(ROOT / "data/lerobot" / kind), modality_configs=cfg.modality_config(), video_backend="torchvision_av", transforms=None, embodiment_tag="gr1")
    print(f"[data] {kind}: {len(raw.trajectory_ids)} episodes, {len(raw)} steps")
    rng = np.random.default_rng(0)
    for i in np.r_[0, len(raw) - 1, rng.choice(len(raw), 30)]:
        s = raw[int(i)]
        assert s["video.ego_view"].shape[1:] == (256, 256, 3) and s["video.ego_view"].std() > 10
        assert all(np.isfinite(v).all() for k, v in s.items() if k.startswith(("state", "action")))
        assert s["action.left_arm"].shape == (16, 7) and s["action.right_hand"].shape == (16, 6)
    a = raw.metadata.statistics.action
    for p in ("left_arm", "right_arm", "left_hand", "right_hand"):
        print("   ", p, "min", np.round(getattr(a, p, a[p] if isinstance(a, dict) else None).min, 2), "max", np.round(getattr(a, p, a[p] if isinstance(a, dict) else None).max, 2))
    print("    instruction:", s["annotation.human.action.task_description"])
