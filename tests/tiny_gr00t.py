"""A cut-down GR00T for testing the training code on a 6 GB laptop: same parts, fewer layers.  -> tests/out/tiny_gr00t"""
import json
import re
import shutil
import sys
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from gr00t_env import BASE

src, out = Path(BASE), ROOT / "tests/out/tiny_gr00t"
LLM, DIT, VL = 1, 2, 1
out.mkdir(parents=True, exist_ok=True)
keep = {}
for f in sorted(src.glob("*.safetensors")):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            for pat, n in ((r"language_model\.model\.layers\.(\d+)\.", LLM), (r"action_head\.model\.transformer_blocks\.(\d+)\.", DIT), (r"vl_self_attention\.transformer_blocks\.(\d+)\.", VL)):
                m = re.search(pat, k)
                if m and int(m[1]) >= n:
                    break
            else:
                keep[k] = s.get_tensor(k)
save_file(keep, out / "model.safetensors", metadata={"format": "pt"})
c = json.loads((src / "config.json").read_text())
c["backbone_cfg"]["select_layer"] = LLM
c["action_head_cfg"]["diffusion_model_cfg"]["num_layers"] = DIT
c["action_head_cfg"]["vl_self_attention_cfg"]["num_layers"] = VL
(out / "config.json").write_text(json.dumps(c, indent=2))
shutil.copytree(src / "experiment_cfg", out / "experiment_cfg", dirs_exist_ok=True)
print(f"{sum(t.numel() for t in keep.values()) / 1e9:.2f} billion numbers")
