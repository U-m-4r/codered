#!/bin/bash
# Short trial of everything, before paying for the long run: real-size training for 70 steps, then that brain drives the G1 for 10 s.
set -euo pipefail
cd /workspace/codered
PY=/workspace/env_gr00t/bin/python
T=outputs/check
export PYTHONUTF8=1
rm -rf $T; mkdir -p $T
$PY tests/test_dataset_loads.py > $T/data.log 2>&1 || { tail -30 $T/data.log; echo "STOP: the demos do not load"; exit 1; }
grep -E "^\[data\]" $T/data.log
sed -e 's/^max_steps:.*/max_steps: 70/' -e 's/^save_steps:.*/save_steps: 70/' -e 's/^keep_steps:.*/keep_steps: [70]/' configs/train.yaml > $T/train.yaml
echo "The untrained GR00T N1.6 on NVIDIA's own demo..."
$PY tests/test_base_model.py > $T/base.log 2>&1 || { tail -30 $T/base.log; echo "STOP: the model does not work on this pod"; exit 1; }
grep -E "^\[base\]" $T/base.log
echo "Training 70 steps at full size..."
$PY train/train.py human --config $T/train.yaml --out $T > $T/train.log 2>&1 || { tail -30 $T/train.log; echo "STOP: training failed, see $T/train.log"; exit 1; }
grep -E "^\[done\]" $T/train.log
S=$(grep -oE "^\[time\] [0-9.]+" $T/train.log | cut -d' ' -f2)
grep -oE "most GPU memory used [0-9.]+ GB" $T/train.log
awk -v s="$S" 'BEGIN{printf "%.2f s per step: %.1f h per brain, %.1f h for both\n", s, s*5000/3600, s*10000/3600}'
echo "GR00T and the simulator together (walking to the table, then 10 s of sorting; no good sorts expected after 70 steps)..."
$PY eval/run_all.py --brains human --model $T/human/checkpoint-70 --scenes tuning --out $T/eval --time_limit 10 || { tail -30 $T/eval/human/tuning/simulator.log; echo "STOP: the robot test failed"; exit 1; }
tail -1 $T/eval/human/tuning/server.log
rm -rf $T/human/checkpoint-70
$PY train/base_g1.py | grep "^\[base\]"
echo; echo "ALL GOOD. Next: bash pod/run.sh"
