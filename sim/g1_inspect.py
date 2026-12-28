"""Read the G1's joint tree and the real collision shapes of its hands from the USD file the simulator uses.

  sim\\run.ps1 g1_inspect.py       -> configs/robot_g1.json, configs/hand_g1.json
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
from isaacsim import SimulationApp
ROOT = Path(__file__).resolve().parent.parent
ISAAC = Path(os.environ.get("ISAAC_HOME", ROOT.parent / "isaacsim"))
app = SimulationApp({"headless": True, "extra_args": ["--portable-root", str(ISAAC / "kit_data")]})
try:
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
    import omni.usd
    url = f"{ISAAC_NUCLEUS_DIR}/Robots/Unitree/G1/g1.usd"
    omni.usd.get_context().open_stage(url)
    for _ in range(40):
        app.update()
    st, xf = omni.usd.get_context().get_stage(), UsdGeom.XformCache()
    v3 = lambda v: [float(x) for x in v]
    quat = lambda q: [float(q.GetReal()), *v3(q.GetImaginary())]
    joints, bodies, hulls, kinds = [], {}, {}, {}
    for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        n = p.GetName()
        if p.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(p)
            a, b = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            d = dict(name=n, type=p.GetTypeName(), parent=a[0].name if a else None, child=b[0].name if b else None, p0=v3(j.GetLocalPos0Attr().Get()), r0=quat(j.GetLocalRot0Attr().Get()),
                     p1=v3(j.GetLocalPos1Attr().Get()), r1=quat(j.GetLocalRot1Attr().Get()))
            if p.IsA(UsdPhysics.RevoluteJoint):
                r = UsdPhysics.RevoluteJoint(p)
                d.update(axis=r.GetAxisAttr().Get(), lo=r.GetLowerLimitAttr().Get(), hi=r.GetUpperLimitAttr().Get())
            joints.append(d)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            W = np.array(xf.GetLocalToWorldTransform(p)).T
            q = Usd.Prim.GetAttribute  # noqa: F841 (kept simple: only the position is used)
            bodies[n] = [W[:3, 3].tolist(), [1.0, 0.0, 0.0, 0.0]]
            if "hand" in n or "wrist" in n or "elbow" in n:
                pts, W = [], np.linalg.inv(W)
                for m in Usd.PrimRange(p, Usd.TraverseInstanceProxies()):
                    if m != p and m.HasAPI(UsdPhysics.RigidBodyAPI):
                        continue
                    if m.HasAPI(UsdPhysics.CollisionAPI):
                        M = W @ np.array(xf.GetLocalToWorldTransform(m)).T
                        ap = m.GetAttribute("physics:approximation")
                        kinds.setdefault(n, []).append((str(m.GetTypeName()), ap.Get() if ap else None))
                        for g in Usd.PrimRange(m, Usd.TraverseInstanceProxies()):
                            if g.IsA(UsdGeom.Mesh):
                                v = np.array(UsdGeom.Mesh(g).GetPointsAttr().Get())
                                G = W @ np.array(xf.GetLocalToWorldTransform(g)).T
                            elif g.IsA(UsdGeom.Gprim):
                                e = np.array(UsdGeom.Gprim(g).ComputeExtentFromPlugins(UsdGeom.Boundable(g), Usd.TimeCode.Default()))
                                v = np.array([[e[i][0], e[j][1], e[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
                                G = W @ np.array(xf.GetLocalToWorldTransform(g)).T
                            else:
                                continue
                            pts.append((G @ np.c_[v, np.ones(len(v))].T).T[:, :3])
                if pts:
                    v = np.unique(np.vstack(pts).round(5), axis=0)
                    h = v[ConvexHull(v).vertices]
                    keep, d = [0], np.linalg.norm(h - h[0], axis=1)
                    while len(keep) < min(64, len(h)) and d.max() > 0.0015:
                        keep.append(int(d.argmax()))
                        d = np.minimum(d, np.linalg.norm(h - h[keep[-1]], axis=1))
                    hulls[n] = h[keep].round(5).tolist()
    (ROOT / "configs/robot_g1.json").write_text(json.dumps(dict(url=url, mpu=UsdGeom.GetStageMetersPerUnit(st), joints=joints, bodies=bodies)))
    (ROOT / "configs/hand_g1.json").write_text(json.dumps(dict(coupled={}, hulls=hulls)))
    out = [f"[g1] {len(joints)} joints, {len(bodies)} bodies"] + [f"[g1] {k}: {len(v)} pts, size {np.ptp(np.array(v), 0).round(3)} min {np.array(v).min(0).round(3)} max {np.array(v).max(0).round(3)} {kinds.get(k)}" for k, v in hulls.items()]
    print("\n".join(out), flush=True)
except BaseException:
    import traceback
    print("[g1] FAILED", traceback.format_exc(), flush=True)
sys.stdout.flush()
app.close()
