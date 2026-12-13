"""Checks the training code after two small trial runs (see train/README.md).  Run in the GR00T environment."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
import gr00t_env  # noqa: F401
import pytest
import train as T

OUT, TINY, CFG = ROOT / "tests/out/trainrun", ROOT / "tests/out/tiny_gr00t", ROOT / "configs/train_tiny.yaml"


def run(brain, cfg):
    r = subprocess.run([sys.executable, str(ROOT / "train/train.py"), brain, "--base", TINY.as_posix(), "--config", str(cfg), "--out", str(OUT)], capture_output=True, text=True, encoding="utf8")
    return r.returncode, r.stdout + r.stderr


def test_finished_run_is_left_alone():
    code, text = run("human", CFG)
    assert code == 0 and "already finished" in text


def test_different_settings_are_refused(tmp_path):
    c = tmp_path / "x.yaml"
    c.write_text(CFG.read_text().replace("0.0001", "0.0002"))
    code, text = run("human", c)
    assert code != 0 and "was started with different ['settings']" in text


def test_test_layouts_are_refused(tmp_path):
    d = tmp_path / "human"
    shutil.copytree(ROOT / "data/lerobot/human/meta", d / "meta")
    f = d / "meta/episodes.jsonl"
    e = [json.loads(x) for x in f.read_text().splitlines()]
    e[3]["layout_id"] = "L11"
    f.write_text("".join(json.dumps(x) + "\n" for x in e))
    with pytest.raises(SystemExit, match="test layouts in the training data"):
        T.check_data(d)


def test_missing_demo_is_refused(tmp_path):
    shutil.copytree(ROOT / "data/lerobot/human/meta", tmp_path / "human/meta")
    with pytest.raises(SystemExit, match="44 demos listed but 0 data files"):
        T.check_data(tmp_path / "human")


@pytest.mark.parametrize("brain", ["human", "control"])
def test_trained_brain_loads_and_moves(brain):
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    from gr00t.model.policy import Gr00tPolicy
    c = DATA_CONFIG_MAP["fourier_gr1_arms_only"]
    p = Gr00tPolicy(model_path=str(OUT / brain / "checkpoint-60"), embodiment_tag="gr1", modality_config=c.modality_config(), modality_transform=c.transform(), device="cuda")
    gr00t_env.use_sdpa_on_windows(p.model)
    obs = {"video.ego_view": np.zeros((1, 256, 256, 3), np.uint8), "annotation.human.action.task_description": ["sort the three cubes into the bins of the same colour"],
           **{f"state.{k}": np.zeros((1, n)) for k, n in (("left_arm", 7), ("right_arm", 7), ("left_hand", 6), ("right_hand", 6))}}
    a = p.get_action(obs)
    assert a["action.left_arm"].shape == (16, 7) and all(np.isfinite(v).all() for v in a.values())
    used = p.metadata.statistics.action["left_arm"]
    rows = np.concatenate([np.stack(pd.read_parquet(f)["action"]) for f in sorted((ROOT / f"data/lerobot/{brain}").rglob("*.parquet"))])[:, :7]
    assert np.allclose(used.min, rows.min(0)) and np.allclose(used.max, rows.max(0))          # the brain scales its output with its own demos
    span = np.array(used.max) - used.min                                                      # GR00T does not clip, so small overshoots are normal
    assert (a["action.left_arm"] > used.min - span).all() and (a["action.left_arm"] < used.max + span).all()
