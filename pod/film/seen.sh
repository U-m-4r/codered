R=/workspace/codered; P=/workspace/seen; rm -rf $P; mkdir -p $P/data; cp -r $R/{sim,eval,configs,train,retarget} $P/; ln -s $R/outputs $P/outputs; ln -s $R/data/waypoints $P/data/waypoints
sed -i "s/^copies: [0-9]*/copies: 24/" $P/configs/eval.yaml
python3 - <<"E"
import json,re
R="/workspace/codered/"; ids=[]
for l in open(R+"data/lerobot/shifted/meta/episodes.jsonl"):
    e=json.loads(l); s=e.get("source_id") or e.get("id"); ids.append(s)
pick=ids[::len(ids)//24][:24]
t=[]
for k,i in enumerate(pick):
    w=json.load(open(f"{R}data/waypoints/shifted/{i}.json")); t.append(dict(id=i,source="trained on",clip=i,seed=2000+k,cubes=w["cubes"],bins=w["bins"]))
json.dump(dict(test=[],tuning=t),open("/workspace/seen/data/eval_layouts.json","w")); print(pick)
E
PYTHONUTF8=1 /workspace/env_gr00t/bin/python -u $P/eval/run_all.py --brains shifted --scenes tuning --port 5650 --model $R/outputs/shifted/checkpoint-10000 --out $P/result
