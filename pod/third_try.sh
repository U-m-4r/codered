#!/bin/bash
# Third try for brain B: record the wider copies, train on from the second try's model, then practice scenes, then the 30 test scenes.
# In tmux:  bash pod/third_try.sh 2>&1 | tee outputs/third_try.log      Before it: retarget/shifted_plans.py wide, retarget/plan_to_waypoints.py wide
set -uo pipefail
cd /workspace/codered; PY=/workspace/env_gr00t/bin/python; V=/workspace/env_isaacsim; export PYTHONUTF8=1
stop() { echo "=== STOPPED: $1"; exit 1; }
if [ ! -f data/lerobot/wide.ready ]; then
  echo "=== record $(date)"
  for i in 0 1; do
    env VIRTUAL_ENV=$V PATH=$V/bin:$PATH OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 LD_PRELOAD=$(find $V/lib/python*/site-packages/isaacsim -name libcarb.env.shim.so | head -1) \
      $V/bin/python sim/record.py --kind wide --part $i/2 --max_envs 66 > outputs/wide_$i.log 2>&1 &
    sleep 20
  done; wait
  grep -q FAILED outputs/wide_*.log && stop "recording failed"
  echo "=== dataset $(date)"
  $PY dataset/to_lerobot.py wide && $PY train/ranges.py wide || stop "dataset"
  $PY dataset/qa_checks.py wide | tail -12
  $PY tests/test_dataset_loads.py wide | grep "^\[data\]" || stop "GR00T cannot read the dataset"
  [ "$(wc -l < data/lerobot/wide/meta/episodes.jsonl)" -ge 550 ] || stop "too few demos"
  touch data/lerobot/wide.ready
fi
while pgrep -f "[e]val/serve.py" > /dev/null; do sleep 3; done            # training needs most of the GPU's memory
echo "=== train $(date)"
$PY -u train/train.py wide --config configs/train_wide.yaml --base outputs/shifted/checkpoint-10000 || stop "training"
echo "=== ALL DONE $(date)"
