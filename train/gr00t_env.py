"""Find GR00T's code, and do without two packages that are hard to install: flash-attn and pytorch3d.

GR00T asks for flash-attn only for speed: we use PyTorch's own attention instead (same maths). pytorch3d is only needed for rotation
formats our robot data does not use; a call to it stops with an error. The laptop and the pod work the same way. If a package is installed, it is used."""
import importlib.machinery as im
import importlib.util
import os
import sys
import types
from pathlib import Path

NEAR = Path(__file__).resolve().parent.parent.parent                   # the folder that holds this repo; GR00T is expected next to it
HOME = Path(os.environ.get("GR00T_HOME", NEAR / "gr00t" if sys.platform == "win32" else NEAR))
GR00T = Path(os.environ.get("GR00T_DIR", HOME / "Isaac-GR00T"))
BASE = os.environ.get("GR00T_BASE", str(HOME / "checkpoints/GR00T-N1.5-3B"))
sys.path.insert(0, str(GR00T / "scripts"))


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = im.ModuleSpec(name, None)

    def missing(k):
        if k.startswith("__"):
            raise AttributeError(k)

        def call(*a, **kw):
            raise RuntimeError(f"{name}.{k} is needed but not installed")
        return call
    m.__getattr__ = missing
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


if importlib.util.find_spec("pytorch3d") is None:
    _stub("pytorch3d", transforms=_stub("pytorch3d.transforms"))
NO_FLASH = importlib.util.find_spec("flash_attn") is None
if NO_FLASH:
    import transformers.modeling_utils  # noqa: F401  must look for flash_attn before the stub exists
    from transformers import PreTrainedModel
    _stub("flash_attn", flash_attn_interface=_stub("flash_attn.flash_attn_interface"), bert_padding=_stub("flash_attn.bert_padding"))

    @classmethod
    def _sdpa(cls, config, *a, **k):                    # same maths as flash attention, slower
        config._attn_implementation = "sdpa"
        return config
    PreTrainedModel._check_and_enable_flash_attn_2 = _sdpa


def use_sdpa(model):
    if NO_FLASH:
        for m in model.modules():
            if getattr(getattr(m, "config", None), "_attn_implementation", None) == "flash_attention_2":
                m.config._attn_implementation = "sdpa"
    return model
