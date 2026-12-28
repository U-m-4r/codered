#!/bin/bash
# The long run, in the background: train B, train C, compare the trainings, test A, B and C, write the report.
#   bash pod/run.sh                  then close the laptop if you like.   Progress:  bash pod/run.sh status
#   bash pod/run.sh --terminate      also deletes this pod at the end, or if something fails. Results stay on the network volume.
# Start it again after any interruption: finished parts are skipped.
set -euo pipefail
cd /workspace/codered
PY=/workspace/env_gr00t/bin/python
LOG=outputs/run.log
mkdir -p outputs
case "${1:-}" in
  status)
    tmux has-session -t codered 2>/dev/null && echo "RUNNING" || echo "NOT RUNNING"
    tr '\r' '\n' < $LOG | grep -vE "^\s*$" | tail -15 | cut -c1-200; exit 0;;
  work)
    [ "${2:-}" = "--terminate" ] && trap 'echo "Deleting this pod in 60 s"; sleep 60; runpodctl remove pod $RUNPOD_POD_ID || runpodctl pod delete $RUNPOD_POD_ID' EXIT
    export PYTHONUTF8=1
    for b in human control; do echo "=== train $b $(date)"; $PY -u train/train.py $b; done
    for b in human control; do echo "=== does $b use its camera?"; $PY tests/test_base_model.py --model outputs/$b/checkpoint-5000 --data data/lerobot/$b 2>&1 | grep -E "^\[base\]|STOP" || echo "WARNING: this check did not run"; done    # only informs; the robot test decides
    $PY train/base_g1.py | grep "^\[base\]"
    echo "=== compare trainings $(date)"; $PY train/report.py
    echo "=== test $(date)"; $PY -u eval/run_all.py || $PY -u eval/run_all.py        # a second try continues where the first stopped
    $PY eval/report.py
    echo "=== ALL DONE $(date)"; exit 0;;
  ""|--terminate) ;;
  *) echo "unknown option $1"; exit 1;;
esac
tmux has-session -t codered 2>/dev/null && { echo "Already running. See: bash pod/run.sh status"; exit 1; }
if [ "${1:-}" = "--terminate" ]; then
  [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl > /dev/null || { echo "STOP: runpodctl is missing, so the pod could not delete itself"; exit 1; }
fi
tmux new-session -d -s codered "bash pod/run.sh work ${1:-} 2>&1 | tee -a $LOG"
echo "Started. Progress: bash pod/run.sh status"
