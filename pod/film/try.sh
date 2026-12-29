# practice scenes with other steps per plan:  try.sh STEPS [checkpoint]
R=/workspace/codered; V=$1; P=/workspace/practice_$V; M=${2:-$R/outputs/shifted/checkpoint-10000}; rm -rf $P; mkdir -p $P/data; cp -r $R/{sim,eval,configs,train,retarget} $P/; ln -s $R/outputs $P/outputs; ln -s $R/data/waypoints $P/data/waypoints
cp $R/data/practice_layouts.json $P/data/eval_layouts.json; sed -i "s/^copies: [0-9]*/copies: 24/; s/^steps_per_plan: [0-9]*/steps_per_plan: $V/" $P/configs/eval.yaml
PYTHONUTF8=1 /workspace/env_gr00t/bin/python -u $P/eval/run_all.py --brains shifted --scenes tuning --port $((5700+V)) --model $M --out $P/result
