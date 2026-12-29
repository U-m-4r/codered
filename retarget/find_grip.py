"""Search for grips the G1's three-finger hand can make on the cube, on its true collision shapes.

The hand comes from above, palm down. For every hand tilt, height and finger shape: the open hand must clear the cube, nothing may touch the
table, and the two fingers and the thumb must close onto opposite faces near the cube's middle.  -> tests/out/grips.json
"""
import json
from multiprocessing import Pool
import numpy as np
from arm import ROOT, Hand, Robot
from real2sim import CFG

H = CFG["grasp"]["object_width_m"] / 2
F0, T1 = np.arange(0.1, 1.571, 0.05), np.arange(-0.70, 0.90, 0.05)


def search(side):
    h, s, out = Hand(Robot("g1", 0.0), side), 1 if side == "left" else -1, []
    fing = {f1: [np.vstack([h.points(h.joints((f0, f1, 0, 0)), k) for k in ("index", "middle")]) for f0 in F0] for f1 in np.arange(0.0, 1.3, 0.15)}
    thumb = {t2: [h.points(h.joints((0, 0, t1, t2)), "thumb") for t1 in T1] for t2 in np.arange(0.0, 1.3, 0.15)}
    palm = np.vstack([h.points(h.joints((0, 0, 0, 0)), k) for k in ("palm", "wrist")])
    for tilt in np.radians(np.arange(-20, 41, 10)):
        down, nx = np.array([np.sin(tilt), -s * np.cos(tilt), 0]), np.array([np.cos(tilt), s * np.sin(tilt), 0])
        z = np.array([0, 0, 1.0])
        loc = lambda p, c: np.column_stack([(p - c) @ nx, (p - c) @ z, (p - c) @ down])          # x fingers(+)/thumb(-), y sideways, z down
        depth = lambda p, c: H - np.abs(loc(p, c)).max(1)
        for cx in np.arange(0.05, 0.131, 0.01):
            for cy in np.arange(0.05, 0.121, 0.005):
                c = np.array([cx, -s * cy, 0.0])
                if depth(palm, c).max() > -0.003 or loc(palm, c)[:, 2].max() > H - 0.006:
                    continue
                side_of = lambda P, V, sign: next((i for i in range(len(V)) if depth(P[i], c).max() > 0), None)
                fs, ts = [], []
                for f1, P in fing.items():
                    i = side_of(P, F0, 1)
                    if i is None or i < 3:
                        continue
                    q = loc(P[i], c)
                    t = q[depth(P[i], c) > -0.004]
                    if t[:, 0].mean() < 0.6 * H or q[:, 2].max() > H - 0.004:                      # must be the far face, above the table
                        continue
                    j = max(range(i), key=lambda j: min(0.018, -depth(P[j], c).max()) - 1e-4 * abs(i - j) - (1 if loc(P[j], c)[:, 2].max() > H - 0.004 else 0))
                    fs.append((f1, F0[i], F0[j], t[:, 2].mean(), -depth(P[j], c).max(), P[j]))
                for t2, P in thumb.items():
                    i = side_of(P, T1, -1)
                    if i is None or i < 2:
                        continue
                    q = loc(P[i], c)
                    t = q[depth(P[i], c) > -0.004]
                    if t[:, 0].mean() > -0.6 * H or q[:, 2].max() > H - 0.004:
                        continue
                    j = max(range(i), key=lambda j: min(0.018, -depth(P[j], c).max()) - 1e-4 * abs(i - j) - (1 if loc(P[j], c)[:, 2].max() > H - 0.004 else 0))
                    ts.append((t2, T1[i], T1[j], t[:, 2].mean(), -depth(P[j], c).max(), P[j]))
                for f in fs:
                    for t in ts:
                        if min(f[4], t[4]) < 0.008:
                            continue
                        way = np.vstack([f[5], t[5]])                                            # straight down over the cube without touching it
                        if max(depth(way, c + down * u).max() for u in np.linspace(0.005, 0.07, 10)) > -0.002:
                            continue
                        score = -60 * abs(f[3] - t[3]) - 40 * abs(f[3]) - 40 * abs(t[3]) + 40 * min(f[4], t[4], 0.015) - 0.3 * abs(np.degrees(tilt)) / 40
                        reach = np.ptp(loc(way, c)[:, 0])
                        out.append(dict(score=round(float(score - 4 * reach), 3), centre=c.round(4).tolist(), axis=(-nx).round(4).tolist(), down=down.round(4).tolist(), hand_tilt=round(float(np.degrees(tilt))),
                                        open=[round(float(v), 3) for v in (f[2], f[0], t[2], t[0])], touch=[round(float(v), 3) for v in (f[1], f[0], t[1], t[0])],
                                        contact_mm=[round(f[3] * 1000, 1), round(t[3] * 1000, 1)], gaps_mm=[round(f[4] * 1000, 1), round(t[4] * 1000, 1)], length_mm=round(reach * 1000)))
    return sorted(out, key=lambda g: -g["score"])


if __name__ == "__main__":
    with Pool(2) as p:
        out = dict(zip(("left", "right"), p.map(search, ("left", "right"))))
    (ROOT / "tests/out").mkdir(exist_ok=True, parents=True)
    (ROOT / "tests/out/grips.json").write_text(json.dumps(out))
    for s, g in out.items():
        print(s, len(g), "grips")
        for x in g[:6]:
            print("  ", x)
        print("   best per hand tilt", {t: next((x["score"] for x in g if x["hand_tilt"] == t), None) for t in range(-20, 41, 10)})
