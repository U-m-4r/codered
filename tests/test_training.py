"""Checks the training code after two small trial runs (see train/README.md).  Run in the GR00T environment."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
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
    e[3]["layout_id"] = "L49"
    f.write_text("".join(json.dumps(x) + "\n" for x in e))
    with pytest.raises(SystemExit, match="test layouts in the training data"):
        T.check_data(d)


def test_missing_demo_is_refused(tmp_path):
    shutil.copytree(ROOT / "data/lerobot/human/meta", tmp_path / "human/meta")
    with pytest.raises(SystemExit, match=r"\d+ demos listed but 0 data files"):
        T.check_data(tmp_path / "human")


@pytest.mark.parametrize("brain", ["human"])
def test_trained_brain_loads_and_moves(brain):
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    p = Gr00tPolicy(embodiment_tag=EmbodimentTag.UNITREE_G1, model_path=str(OUT / brain / "checkpoint-60"), device="cuda")
    state = {k: np.zeros((2, 1, n), np.float32) for k, n in (("left_leg", 6), ("right_leg", 6), ("waist", 3), ("left_arm", 7), ("right_arm", 7), ("left_hand", 7), ("right_hand", 7))}
    video = {p.modality_configs["video"].modality_keys[0]: np.zeros((2, 1, 256, 256, 3), np.uint8)}
    a, _ = p.get_action(dict(video=video, state=state, language={p.language_key: [["sort the three cubes into the bins of the same colour"]] * 2}))
    assert a["left_arm"].shape == (2, 30, 7) and all(np.isfinite(v).all() for v in a.values())
    used = json.loads((OUT / brain / "checkpoint-60/statistics.json").read_text())["unitree_g1"]      # must be the ranges of our demos
    ours = json.loads((ROOT / "data/lerobot/human/meta/relative_stats.json").read_text())
    assert np.allclose(used["relative_action"]["left_arm"]["max"], ours["left_arm"]["max"])
    limit = np.array(used["relative_action"]["left_arm"]["max"])                            # moves are relative to the current joints, here 0
    assert (a["left_arm"] <= limit + 1e-4).all()


def test_only_the_right_parts_were_trained():
    import report
    c = report.change(TINY, OUT / "human/checkpoint-60")
    assert all((v.startswith("0 ") if g.endswith("(frozen)") else v > 0) for g, v in c.items()), c
