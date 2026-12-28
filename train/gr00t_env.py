"""Find GR00T N1.6's code, and do without flash-attn, which is hard to install.

GR00T asks for flash-attn only for speed: we use PyTorch's own attention instead (same maths). The laptop and the pod work the same way."""
import importlib.machinery as im
import os
import sys
import types
from pathlib import Path

NEAR = Path(__file__).resolve().parent.parent.parent                   # the folder that holds this repo; GR00T is expected next to it
HOME = Path(os.environ.get("GR00T_HOME", NEAR / "gr00t16" if sys.platform == "win32" else NEAR))
GR00T = Path(os.environ.get("GR00T_DIR", HOME / "Isaac-GR00T"))
BASE = os.environ.get("GR00T_BASE", str(HOME / "checkpoints/GR00T-N1.6-3B"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import transformers.modeling_flash_attention_utils  # noqa: E402,F401  must look for flash_attn before the stand-in exists
import transformers.modeling_utils as mu  # noqa: E402
import transformers.utils as tu  # noqa: E402


def packed_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, dropout_p=0.0, softmax_scale=None, causal=False, **_):
    """GR00T puts all pictures of a batch in one long row (tokens, heads, size). Each picture must only see itself, so they are taken apart first."""
    n = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).tolist()
    if n != (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).tolist():
        raise ValueError("questions and keys are packed differently")

    def attend(*x):
        return F.scaled_dot_product_attention(*(t.transpose(-3, -2) for t in x), dropout_p=dropout_p, is_causal=causal, scale=softmax_scale).transpose(-3, -2)
    if len(set(n)) == 1:                                               # pictures of one size: all at once
        return attend(*(t.unflatten(0, (len(n), n[0])) for t in (q, k, v))).flatten(0, 1)
    return torch.cat([attend(*x) for x in zip(q.split(n), k.split(n), v.split(n))])


def _absent(*a, **k):
    raise RuntimeError("this part of flash-attn is not replaced")


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = im.ModuleSpec(name, None)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


_stub("flash_attn", flash_attn_func=_absent, flash_attn_varlen_func=packed_attention, flash_attn_varlen_qkvpacked_func=_absent,
      bert_padding=_stub("flash_attn.bert_padding", index_first_axis=_absent, pad_input=_absent, unpad_input=_absent))
tu.is_flash_attn_2_available = lambda: True                            # read by GR00T's vision code when it is loaded
tu.is_flash_attn_greater_or_equal = lambda v: False
tu.is_flash_attn_greater_or_equal_2_10 = lambda: True


@classmethod
def _accept(cls, config, *a, **k):
    config._attn_implementation = "flash_attention_2"
    return config


mu.PreTrainedModel._check_and_enable_flash_attn_2 = _accept
from gr00t.model.modules.eagle_backbone import EagleBackbone  # noqa: E402

_init = EagleBackbone.__init__


def _with_sdpa(self, *a, **k):                                         # the language part has ordinary rows, so PyTorch's attention fits directly
    _init(self, *a, **k)
    self.model.language_model.config._attn_implementation = "sdpa"
    assert self.model.language_model.model.config._attn_implementation == "sdpa"


EagleBackbone.__init__ = _with_sdpa
