"""Registers NVIDIA's own GR1 profile (which joints, which camera, 16 moves ahead) for training, read from the GR00T N1.6 model itself.

The training code ships without it, although the model was pretrained with it. Using it unchanged means that the untrained brain (A) and
both trained ones (B, C) get the same inputs, the same outputs and the same scaling of the joints. Passed to NVIDIA's script as --modality-config-path."""
import json
from pathlib import Path

from gr00t_env import BASE
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS, register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.utils import parse_modality_configs

TAG = EmbodimentTag.GR1
PROFILE = parse_modality_configs(json.loads((Path(BASE) / "processor_config.json").read_text())["processor_kwargs"]["modality_configs"])[TAG.value]
CAMERA = PROFILE["video"].modality_keys[0]
if TAG.value not in MODALITY_CONFIGS:
    register_modality_config(PROFILE, TAG)
