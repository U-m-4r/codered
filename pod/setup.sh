#!/bin/bash
# Prepares a rented RunPod GPU. Run on the pod:  bash /workspace/codered/pod/setup.sh
# Everything goes to /workspace (the network volume) and is kept there. On a later pod with the same volume only the small system part runs again.
# Versions are the ones tested on the laptop (pod/*.lock.txt).
set -euo pipefail
W=/workspace
REPO=$W/codered
GROOT_COMMIT=5dc80c4afd726b34faad1d8f7e007a13b34e4c88          # tag n1.6.1-release
LAB_TAG=v3.0.0
LAB_COMMIT=e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
MODEL_REV=d0814e7ecb19202e7c8468b46098b0b7ef3a6d61
say() { echo; echo "=== $* ($(date +%H:%M:%S))"; }
stop() { echo; echo "STOP: $*"; exit 1; }
have() { [ "$(cat "$1" 2>/dev/null)" = "$2" ]; }                # a part is finished only if its marker holds the version we want

say "1/6 Is this the right kind of pod?"
command -v nvidia-smi > /dev/null || stop "no NVIDIA GPU on this pod"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
GLIBC=$(getconf GNU_LIBC_VERSION | awk '{print $2}')
echo "GPU: $GPU, $MEM MiB | driver $DRIVER | glibc $GLIBC | RAM $(free -g | awk '/Mem/{print $2}') GB | shared memory $(df -h /dev/shm | awk 'NR==2{print $2}')"
at_least() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" = "$1" ]; }
at_least 580.65.06 "$DRIVER" || stop "driver $DRIVER is too old (580.65.06 or newer needed). Terminate this pod and filter for a newer CUDA version."
at_least 2.35 "$GLIBC" || stop "this image is too old. Choose one with Ubuntu 22.04 or 24.04."
[ "$MEM" -ge 40000 ] || stop "less than 40 GB GPU memory; training needs a 48 GB card"
case "$GPU" in *A100*|*H100*|*H200*|*B200*|*V100*) stop "$GPU cannot draw camera pictures in Isaac Sim (no RT cores)";; esac
mountpoint -q $W || stop "/workspace is not a separate disk. Without the network volume everything is lost when the pod ends."
[ -d $REPO/.git ] || stop "clone the repo to $REPO first (see pod/README.md)"

say "2/6 System packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends git git-lfs curl ca-certificates tmux build-essential libglib2.0-0 libgl1 libglu1-mesa libegl1 libgomp1 libvulkan1 vulkan-tools \
  libx11-6 libxext6 libxrender1 libxt6 libsm6 libice6 libxrandr2 libxi6 libxcursor1 libxinerama1 > /dev/null
# Camera pictures need the NVIDIA Vulkan driver inside the pod.
sees_nvidia() { local v; v=$(vulkaninfo --summary 2>/dev/null || true); [[ "$v" == *NVIDIA* ]]; }
if ! sees_nvidia; then
  [[ "$(ldconfig -p)" == *libGLX_nvidia.so.0* ]] || stop "the graphics part of the driver is missing. Edit the pod and set the environment variable NVIDIA_DRIVER_CAPABILITIES=all"
  mkdir -p /etc/vulkan/icd.d
  echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}}' > /etc/vulkan/icd.d/nvidia_icd.json
  sees_nvidia || stop "Vulkan does not see the NVIDIA card, so Isaac Sim could not draw camera pictures. Try another pod."
fi
echo "Vulkan sees the NVIDIA card"

say "3/6 Python"
export UV_INSTALL_DIR=$W/tools/uv UV_PYTHON_INSTALL_DIR=$W/tools/python UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600
[ -x $UV_INSTALL_DIR/uv ] || curl -LsSf https://astral.sh/uv/0.13.13/install.sh | env UV_NO_MODIFY_PATH=1 sh
UV=$UV_INSTALL_DIR/uv
$UV python install -q 3.10 3.12

checkout() {                                                    # folder, url, what to fetch, commit it must be
  [ -d "$1/.git" ] || { mkdir -p "$1"; git -C "$1" init -q; git -C "$1" remote add origin "$2"; }
  if [ "$(git -C "$1" rev-parse HEAD 2>/dev/null)" != "$4" ]; then
    git -C "$1" fetch -q --depth 1 origin "$3"
    git -C "$1" checkout -q FETCH_HEAD
  fi
  [ "$(git -C "$1" rev-parse HEAD)" = "$4" ] || stop "$1 is not at commit $4"
}

say "4/6 GR00T (about 5 GB of packages)"
checkout $W/Isaac-GR00T https://github.com/NVIDIA/Isaac-GR00T.git $GROOT_COMMIT $GROOT_COMMIT
git -C $W/Isaac-GR00T lfs install --local > /dev/null
git -C $W/Isaac-GR00T lfs pull --include "demo_data/gr1.PickNPlace/*"          # NVIDIA's demos, used by tests/test_base_model.py
LOCK=$(sha256sum < $REPO/pod/gr00t.lock.txt | cut -c1-16)
if ! have $W/env_gr00t/ready "$LOCK"; then
  $UV venv -q --clear --python 3.10 $W/env_gr00t
  $UV pip install -q --python $W/env_gr00t/bin/python --no-deps -r $REPO/pod/gr00t.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
  $UV pip install -q --python $W/env_gr00t/bin/python --no-deps -e $W/Isaac-GR00T
  (cd $REPO && $W/env_gr00t/bin/python -c "import sys; sys.path.insert(0, 'train'); import gr00t_env, torch, decord, gr00t.experiment.experiment; assert torch.cuda.is_available(); print('GR00T code loads, torch', torch.__version__)")
  echo "$LOCK" > $W/env_gr00t/ready
fi

say "5/6 GR00T N1.6 model (6.6 GB)"
MODEL=$W/checkpoints/GR00T-N1.6-3B
if ! have $MODEL/ready $MODEL_REV; then
  $W/env_gr00t/bin/huggingface-cli download nvidia/GR00T-N1.6-3B --revision $MODEL_REV --local-dir $MODEL > /dev/null
  [ "$(cat $MODEL/*.safetensors | wc -c)" = 6573374552 ] || stop "the model download is incomplete, run setup.sh again"
  echo $MODEL_REV > $MODEL/ready
fi

say "6/6 Isaac Sim and Isaac Lab (the big one)"
export OMNI_KIT_ACCEPT_EULA=YES                                  # NVIDIA Omniverse licence, accepted by the team (Dec 2026); without this the setup waits for an answer
checkout $W/IsaacLab https://github.com/isaac-sim/IsaacLab.git refs/tags/$LAB_TAG $LAB_COMMIT
LOCK=$(sha256sum < $REPO/pod/isaac.lock.txt | cut -c1-16)
if ! have $W/env_isaacsim/ready "$LOCK"; then
  $UV venv -q --clear --python 3.12 $W/env_isaacsim
  $UV pip install -q --python $W/env_isaacsim/bin/python --no-deps -r $REPO/pod/isaac.lock.txt --extra-index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease allow
  for p in $W/IsaacLab/source/*/pyproject.toml; do
    $UV pip install -q --python $W/env_isaacsim/bin/python --no-deps -e "$(dirname $p)"
  done
  $W/env_isaacsim/bin/python -c "import torch, isaaclab, isaacsim; assert torch.cuda.is_available(); print('Isaac loads, torch', torch.__version__)"
  echo "$LOCK" > $W/env_isaacsim/ready
fi

say "Done. Used in /workspace: $(du -sh --exclude=lost+found $W 2>/dev/null | cut -f1)"
[ -f $REPO/data/lerobot/human/meta/info.json ] && [ -f $REPO/data/lerobot/control/meta/info.json ] || echo "Still missing: the demos. Run pod\\copy.ps1 upload on the laptop."
echo "Next: bash $REPO/pod/check.sh"
