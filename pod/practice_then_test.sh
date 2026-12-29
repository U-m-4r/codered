#!/bin/bash
# After pod/second_try.sh has trained: choose one setting on 24 practice scenes (data/practice_layouts.json), then run the 30 test scenes once with it.
# The only choice: does the brain look again after 16 moves (as in the first try) or after 8. More correct practice cubes wins; a tie keeps 16.
set -uo pipefail
R=/workspace/codered; M=$R/outputs/shifted/checkpoint-10000; PY=/workspace/env_gr00t/bin/python
export PYTHONUTF8=1
until grep -q "^=== test" $R/outputs/second_try.log; do tmux has-session -t second 2>/dev/null || { echo "STOP: training did not finish"; exit 1; }; sleep 1; done
tmux kill-session -t second; sleep 2; pkill -f "eval/[r]un_all.py"; pkill -f "eval/[s]erve.py"; pkill -f "sim/[e]valuate.py"; sleep 5
rm -rf $R/outputs/eval/shifted
copy() { rm -rf $1; mkdir -p $1/data; cp -r $R/{sim,eval,configs,train,retarget} $1/; ln -s $R/outputs $1/outputs; ln -s $R/data/waypoints $1/data/waypoints; cp $2 $1/data/eval_layouts.json; sed -i "s/^steps_per_plan: [0-9]*/steps_per_plan: $3/" $1/configs/eval.yaml; }
echo "=== practice $(date)"
for v in 16 8; do
  P=/workspace/practice_$v; copy $P $R/data/practice_layouts.json $v; sed -i "s/^copies: [0-9]*/copies: 24/" $P/configs/eval.yaml
  $PY -u $P/eval/run_all.py --brains shifted --scenes tuning --port $((5700 + v)) --model $M --out $P/result > $P.log 2>&1 &
  sleep 45
done; wait
grep -h "^\[evaluate\]" /workspace/practice_*.log
BEST=$(python3 -c "
import json
s={}
for v in (16,8):
    try: s[v]=sum(e['correct'] for e in json.load(open(f'/workspace/practice_{v}/result/shifted/tuning/episodes.json')))
    except Exception: s[v]=-1
print(8 if s[8]>s[16] else 16)")
echo "=== chosen: $BEST moves; test $(date)"
P=/workspace/final; copy $P $R/data/eval_layouts.json $BEST
T="$PY -u $P/eval/run_all.py --brains shifted --model $M --out $R/outputs/eval_second"; $T || $T
echo "=== ALL DONE $(date)"
