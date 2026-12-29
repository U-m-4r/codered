#!/bin/bash
# Brain B, second try, in the background: record more demos of our own layouts, train, test, report.
#   bash pod/second_try.sh              Progress:  bash pod/second_try.sh status
# Before it: python retarget/shifted_plans.py && python retarget/plan_to_waypoints.py shifted
# Start it again after any interruption: finished parts are skipped. The first try's files are not touched.
set -euo pipefail
cd /workspace/codered
PY=/workspace/env_gr00t/bin/python
LOG=outputs/second_try.log
RECORDERS=${RECORDERS:-2} COPIES=${COPIES:-8}
mkdir -p outputs
record() {
  local venv=/workspace/env_isaacsim shim
  shim=$(find $venv/lib/python*/site-packages/isaacsim -name libcarb.env.shim.so | head -1)
  for i in $(seq 0 $((RECORDERS - 1))); do
    VIRTUAL_ENV=$venv PATH=$venv/bin:$PATH OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES LD_PRELOAD=$shim PYTHONUNBUFFERED=1 \
      $venv/bin/python sim/record.py --kind shifted --part $i/$RECORDERS --max_envs $COPIES "$@" > outputs/record_$i.log 2>&1 &
    sleep 25                                                   # both write the same small bin files at start-up
  done
  wait
  grep -h "^\[record\]" outputs/record_*.log | tail -$((RECORDERS * 2))
}
case "${1:-}" in
  status)
    tmux has-session -t second 2>/dev/null && echo "RUNNING" || echo "NOT RUNNING"
    for f in outputs/record_*.log; do grep "^\[record\]" $f | tail -1; done
    tr '\r' '\n' < $LOG | grep -vE "^\s*$" | tail -12 | cut -c1-200; exit 0;;
  trial) shift; record "$@"; exit 0;;
  work)
    export PYTHONUTF8=1
    if [ ! -f data/lerobot/shifted.ready ]; then
      echo "=== record $(date)"; record; grep -q FAILED outputs/record_*.log && { echo "=== STOPPED: recording failed"; exit 1; }
      echo "=== dataset $(date)"; $PY dataset/to_lerobot.py shifted; $PY train/ranges.py shifted
      $PY dataset/qa_checks.py shifted | tail -12; $PY tests/test_dataset_loads.py shifted | grep "^\[data\]"
      n=$(wc -l < data/lerobot/shifted/meta/episodes.jsonl); [ "$n" -ge 250 ] || { echo "=== STOPPED: only $n demos"; exit 1; }
      cp data/qa_report.md outputs/qa_shifted.md; touch data/lerobot/shifted.ready
    fi
    echo "=== train $(date)"; $PY -u train/train.py shifted --config configs/train_shifted.yaml
    M=outputs/shifted/checkpoint-10000
    echo "=== does it use its camera?"; $PY tests/test_base_model.py --model $M --data data/lerobot/shifted 2>&1 | grep -E "^\[base\]|STOP" || echo "WARNING: this check did not run"
    echo "=== test $(date)"; T="$PY -u eval/run_all.py --brains shifted --model /workspace/codered/$M"; $T || $T
    $PY eval/report.py
    echo "=== ALL DONE $(date)"; exit 0;;
  "") ;;
  *) echo "unknown option $1"; exit 1;;
esac
tmux has-session -t second 2>/dev/null && { echo "Already running. See: bash pod/second_try.sh status"; exit 1; }
tmux new-session -d -s second "RECORDERS=$RECORDERS COPIES=$COPIES bash pod/second_try.sh work 2>&1 | tee -a $LOG"
echo "Started. Progress: bash pod/second_try.sh status"
