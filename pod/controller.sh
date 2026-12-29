#!/bin/bash
# Fits the third try into the morning of 29 Dec. In tmux next to pod/third_try.sh and pod/practice_then_test.sh.
# 1. Recording stops after three of four groups, or at the time in $1 (UTC, HH:MM); finished groups are kept.
# 2. The second try's changed-looks test waits until training is over: both do not fit on the GPU.
# 3. After training: third try on the 30 test scenes, next to it the second try's changed looks, then the third try's changed looks.
set -uo pipefail
R=/workspace/codered; PY=/workspace/env_gr00t/bin/python; END=$(date -u -d "$1" +%s); cd $R; export PYTHONUTF8=1
( while pgrep -f "sim/[r]ecord.py --kind wide" > /dev/null; do
    a=$(grep -c "^.record. 198/" outputs/wide_0.log); b=$(grep -c "^.record. 198/" outputs/wide_1.log)
    if [ "$a" -gt 0 ] && [ "$b" -gt 0 ] || [ "$(date -u +%s)" -ge "$END" ]; then
      echo "=== recording stopped on purpose $(date)"; pkill -9 -f "sim/[r]ecord.py --kind wide"; fi
    sleep 3
  done ) &
( until grep -q "shifted/test 30/30" outputs/after.log || ! tmux has-session -t after 2>/dev/null; do sleep 2; done
  until [ -f outputs/eval_second/shifted/test/finished ] || ! tmux has-session -t after 2>/dev/null; do sleep 1; done
  echo "=== second try's test done, changed looks later $(date)"; tmux kill-session -t after 2>/dev/null; sleep 2
  pkill -f "final/eval/[r]un_all.py"; pkill -f "final/sim/[e]valuate.py"; pkill -f "final/eval/[s]erve.py" ) &
wait
until grep -qE "=== ALL DONE|STOPPED" outputs/third_try.log || ! tmux has-session -t third 2>/dev/null; do sleep 3; done
W=$R/outputs/wide/checkpoint-5000; S=$R/outputs/shifted/checkpoint-10000; RUN="$PY -u /workspace/final/eval/run_all.py"
echo "=== last tests $(date)"
$RUN --brains shifted --scenes changed --port 5801 --model $S --out $R/outputs/eval_second > outputs/last_second.log 2>&1 &
if [ -f $W/trainer_state.json ]; then sleep 30
  $RUN --brains wide --scenes test --port 5802 --model $W --out $R/outputs/eval_third > outputs/last_third.log 2>&1 &
  sleep 30; $RUN --brains wide --scenes changed --port 5803 --model $W --out $R/outputs/eval_third > outputs/last_third_changed.log 2>&1 &
fi; wait
echo "=== CONTROLLER DONE $(date)"
