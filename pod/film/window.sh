#!/bin/bash
# Any simulator script with the real Isaac Sim window on the pod screen:  bash window.sh replay.py --kind shifted --max_envs 16
cd /workspace/codered; V=/workspace/env_isaacsim
export DISPLAY=:1 VIRTUAL_ENV=$V PATH=$V/bin:$PATH OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
export LD_PRELOAD=$(find $V/lib/python*/site-packages/isaacsim -name libcarb.env.shim.so | head -1)
exec $V/bin/python sim/"$@" --visualizer kit
