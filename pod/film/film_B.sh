#!/bin/bash
# Trained brain B sorting by itself, live in the Isaac Sim window, and the pod screen filmed.  film_B.sh STEPS_PER_PLAN scene_id...
# A run of its own for the camera, on practice scenes; its scores are never reported as results.
set -uo pipefail
R=/workspace/codered; P=/workspace/film_B; STEPS=$1; shift
rm -rf $P; mkdir -p $P/data; cp -r $R/{sim,eval,configs,train,retarget} $P/; ln -s $R/outputs $P/outputs; ln -s $R/data/waypoints $P/data/waypoints
sed -i "s/^steps_per_plan: [0-9]*/steps_per_plan: $STEPS/; s/^copies: [0-9]*/copies: $#/" $P/configs/eval.yaml
python3 - "$@" <<"E"
import json,sys
d=json.load(open("/workspace/codered/data/practice_layouts.json")); by={s["id"]:s for s in d["tuning"]}
json.dump(dict(test=[],tuning=[by[i] for i in sys.argv[1:]]),open("/workspace/film_B/data/eval_layouts.json","w"))
f="/workspace/film_B/sim/evaluate.py"; s=open(f).read()
a="    cam, t0 = ws.scene[\"ego\"], time.time()\n"; assert s.count(a)==1
s=s.replace(a,a+"    o = ws.origins.cpu().numpy()[0]\n    ws.sim.set_camera_view((o + [2.0, 1.3, 1.9]).tolist(), (o + [0.25, 0.0, 0.85]).tolist())\n")
assert s.count("ws.walk_in(q0)")==1; s=s.replace("ws.walk_in(q0)","ws.walk_in(q0, each=lambda: None)")
open(f,"w").write(s)
E
cd $P; export PYTHONUTF8=1 DISPLAY=:1
/workspace/env_gr00t/bin/python -u eval/run_all.py --brains shifted --scenes tuning --port 5790 --model $R/outputs/shifted/checkpoint-10000 --out $P/result --visualizer kit
