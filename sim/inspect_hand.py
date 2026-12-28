"""Save the GR1T2 hands' real collision shapes and finger couplings to configs/hand_gr1t2.json."""
import json
import os
from pathlib import Path
import numpy as np
from isaacsim import SimulationApp
ROOT = Path(__file__).resolve().parent.parent
ISAAC = Path(os.environ.get("ISAAC_HOME", ROOT.parent / "isaacsim"))
app = SimulationApp({"headless": True, "extra_args": ["--portable-root", str(ISAAC / "kit_data")]})
from pxr import Usd, UsdPhysics, UsdGeom
from scipy.spatial import ConvexHull
import omni.usd
omni.usd.get_context().open_stage(json.loads((ROOT / "configs/robot_gr1t2.json").read_text())["url"])
for _ in range(30): app.update()
st = omni.usd.get_context().get_stage()
xf, out = UsdGeom.XformCache(), dict(coupled={}, hulls={})
for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
    n = p.GetName()
    g = p.GetAttribute("physxMimicJoint:rotZ:gearing")
    if g and g.HasAuthoredValue():
        ref = p.GetRelationship("physxMimicJoint:rotZ:referenceJoint").GetTargets()[0].name
        out["coupled"][n] = [ref, -g.Get()]                      # joint = ratio * reference joint
    if p.HasAPI(UsdPhysics.RigidBodyAPI) and (n[:2] in ("L_", "R_") or "hand" in n):
        W = np.linalg.inv(np.array(xf.GetLocalToWorldTransform(p)).T); pts = []
        for m in Usd.PrimRange(p, Usd.TraverseInstanceProxies()):
            if m.HasAPI(UsdPhysics.CollisionAPI) and m.IsA(UsdGeom.Mesh):
                v = np.array(UsdGeom.Mesh(m).GetPointsAttr().Get()); M = np.array(xf.GetLocalToWorldTransform(m)).T
                pts.append((W @ M @ np.c_[v, np.ones(len(v))].T).T[:, :3])
        if pts:
            v = np.vstack(pts); h = v[ConvexHull(v).vertices]
            keep = [0]                                             # spread-out subset of the hull
            d = np.linalg.norm(h - h[0], axis=1)
            while len(keep) < min(64, len(h)) and d.max() > 0.0015:
                keep.append(int(d.argmax())); d = np.minimum(d, np.linalg.norm(h - h[keep[-1]], axis=1))
            out["hulls"][n] = h[keep].round(5).tolist()
json.dump(out, open(ROOT / "configs/hand_gr1t2.json", "w"))
print("[hand]", out["coupled"]); print("[hand]", {k: len(v) for k, v in out["hulls"].items()})
app.close()
