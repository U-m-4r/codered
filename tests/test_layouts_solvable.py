"""Can the arm physically sort the held-out layouts? Writes throwaway plans to tests/out/test_plans, never used for training."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "retarget"))
import plan_to_waypoints as P
out = ROOT / "tests/out/test_plans"; out.mkdir(parents=True, exist_ok=True)
for f in sorted((ROOT / "data/waypoints/test_layouts").glob("*.json")):
    d, plan = json.loads(f.read_text()), json.loads((ROOT / "data/extracted" / f.name).read_text())
    d["waypoints"] = P.waypoints(plan); bad = P.check(d["waypoints"], d["cubes"])
    d.update(qa=dict(accepted=not bad, problems=bad), hand_joints={s: a.grip_joints for s, a in P.arms().items()},
             home_joints={n: float(v) for a in P.arms().values() for n, v in zip(a.names, a.home)})
    (out / f.name).write_text(json.dumps(d)); print(f.stem, "ok" if not bad else bad[:2])
