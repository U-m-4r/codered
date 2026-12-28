"""NVIDIA's own Unitree G1 profile of GR00T N1.6 (which joints, which camera, 30 moves ahead). It ships with their training code; nothing is changed.

Joint ranges are different: NVIDIA's model file has none for this profile, so they come from our demos (train/ranges.py)."""
from gr00t_env import BASE  # noqa: F401
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag

TAG = EmbodimentTag.UNITREE_G1
PROFILE = MODALITY_CONFIGS[TAG.value]
CAMERA = PROFILE["video"].modality_keys[0]
AHEAD = len(PROFILE["action"].delta_indices)
