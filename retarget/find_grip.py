"""Search for precision grips the real (6-motor, linked-joint) hand can make on the cube.

Samples where the cube sits in the hand, then checks on the true collision shapes: the open hand clears the cube and can
come straight down over it, nothing touches the table, and fingers and thumb close onto opposite faces, in line.
"""
import json, sys
import numpy as np
from arm import ROOT, Robot

H = 0.0275
D = json.loads((ROOT / "configs/hand_gr1t2.json").read_text())


class Shape:
    def __init__(self, side):
        self.r, self.side, self.S = Robot("gr1t2", 0.93), side, side[0].upper()
        self.link = f"{side}_hand_pitch_link"
        self.home = np.linalg.inv(self.r.fk(self.link, {}))
        self.c = D["coupled"]
        self.palm = np.array(D["hulls"][self.link])

    def _pts(self, links, q):
        out = []
        for l in links:
            m, v = self.home @ self.r.fk(l, q), np.array(D["hulls"][l])
            i, j = np.triu_indices(len(v), 1)                      # hull vertices, plus points along the links between near ones
            near = np.linalg.norm(v[i] - v[j], axis=1) < 0.012
            v = np.vstack([v, (v[i[near]] + v[j[near]])[::6] / 2])
            out.append((m[:3, :3] @ v.T).T + m[:3, 3])
        return np.vstack(out)

    def fingers(self, f, names=("index", "middle", "ring", "pinky")):
        q, S = {}, self.S
        for n in names:
            q[f"{S}_{n}_proximal_joint"] = f
            q[f"{S}_{n}_intermediate_joint"] = f * self.c[f"{S}_{n}_intermediate_joint"][1]
        return [self._pts([f"{S}_{n}_{p}_link" for p in ("proximal", "intermediate")], q) for n in names]

    def thumb(self, yaw, p):
        S = self.S
        q = {f"{S}_thumb_proximal_yaw_joint": yaw, f"{S}_thumb_proximal_pitch_joint": p, f"{S}_thumb_distal_joint": p * self.c[f"{S}_thumb_distal_joint"][1]}
        return self._pts([f"{S}_thumb_proximal_base_link", f"{S}_thumb_proximal_link", f"{S}_thumb_distal_link"], q)


def depth(pts, c, R):
    """How far each point is inside the cube (negative = outside, box distance)."""
    return H - np.abs((pts - c) @ R).max(1)


def search(side, n=60000, seed=0):
    from collections import Counter
    s, rng, why = Shape(side), np.random.default_rng(seed), Counter()
    F, P, Y = np.linspace(0, -1.5, 31), np.linspace(0, 1.2, 25), np.linspace(-1.7, 0, 18)
    FP = [s.fingers(f) for f in F]
    TP = [[s.thumb(y, p) for p in P] for y in Y]
    sy, sx = np.sign(FP[12][0][:, 1].mean()), np.sign(FP[0][0][:, 0].mean())      # sides of: palm, index finger
    thumb_mid = np.array([[np.median(b[-90:], 0) for b in a] for a in TP])
    found = []
    for _ in range(n):
        iy, ip, jf = rng.integers(len(Y)), rng.integers(2, len(P)), rng.integers(0, len(F))
        tip_t, tip_f = thumb_mid[iy, ip], np.median(FP[jf][0][-90:], 0)
        nx = tip_t - tip_f
        if not 0.045 < np.linalg.norm(nx) < 0.095:                # start from thumb and index tips about a cube apart
            continue
        c = (tip_t + tip_f) / 2 + rng.normal(0, 0.006, 3)
        nx = nx / np.linalg.norm(nx) + rng.normal(0, 0.12, 3); nx /= np.linalg.norm(nx)
        fwd = np.array([0, 0, -1.0]); fwd -= nx * (fwd @ nx); fwd /= np.linalg.norm(fwd)
        side_v, th = np.cross(nx, fwd), rng.uniform(-1.4, 1.4)    # fingers' lean from straight down
        down = fwd * np.cos(th) + side_v * np.sin(th)
        R = np.column_stack([nx, np.cross(down, nx), -down])
        table = c @ down + H
        if depth(s.palm, c, R).max() > -0.002 or (s.palm @ down).max() > table - 0.004:
            why["palm"] += 1; continue
        # each side closes until contact (fingers from straight, thumb from fully open)
        fi = next((i for i in range(len(F)) if max(depth(q, c, R).max() for q in FP[i]) > 0), None)
        ti = next((i for i in range(len(P)) if depth(TP[iy][i], c, R).max() > 0), None)
        if fi is None or ti is None or ti < 2 or fi < 1:
            why["no opening"] += 1; continue
        gap = lambda q: -depth(q, c, R).max()
        fo = max(range(fi), key=lambda i: min(0.012, min(gap(q) for q in FP[i])) + 1e-5 * i)
        to = max(range(ti), key=lambda i: min(0.015, gap(TP[iy][i])) + 1e-5 * i)
        of, ot = min(gap(q) for q in FP[fo]), gap(TP[iy][to])
        if of < 0.004 or ot < 0.008:
            why["opening too small"] += 1; continue
        allp = np.vstack(FP[fo] + [TP[iy][to]])
        if max(depth(np.vstack([allp, s.palm]), c + down * h, R).max() for h in np.linspace(0.005, 0.07, 10)) > -0.003:
            why["cannot come down over it"] += 1; continue
        low = max((allp @ down).max(), max((q @ down).max() for q in FP[fi]), (TP[iy][ti] @ down).max())
        if low > table - 0.004:
            why["touches table"] += 1; continue
        near = lambda q: q[depth(q, c, R) > -0.004]
        pf, pt = near(np.vstack(FP[fi])), near(TP[iy][ti])
        lf, lt = (pf - c) @ R, (pt - c) @ R
        ff, tt = np.abs(lf).argmax(1) == 0, np.abs(lt).argmax(1) == 0
        if ff.sum() == 0 or tt.sum() == 0 or lf[ff, 0].mean() * lt[tt, 0].mean() > 0 or ff.mean() < 0.5 or tt.mean() < 0.5:
            why["not opposite faces"] += 1; continue
        a, b = lf[ff].mean(0), lt[tt].mean(0)
        off = np.linalg.norm(a[1:] - b[1:])
        if off > 0.012 or np.abs(np.r_[a[1:], b[1:]]).max() > 0.021:
            why["not in line"] += 1; continue
        mf = np.median(FP[min(fi + 1, 30)][0][-90:], 0) - np.median(FP[fi][0][-90:], 0)
        mt = thumb_mid[iy, min(ti + 1, 24)] - thumb_mid[iy, ti]
        pushf, pusht = float(mf @ nx / np.linalg.norm(mf)), float(-mt @ nx / np.linalg.norm(mt))
        if pusht < 0.5:
            why["thumb slides"] += 1; continue
        wide = max((lf[ff][:, 1:].max(0) - lf[ff][:, 1:].min(0)).max(), 0)
        score = pusht + 0.5 * pushf - off * 25 - np.linalg.norm(np.r_[a[1:], b[1:]]) * 8 + 40 * min(of, 0.01) + 25 * min(ot, 0.015) + 8 * wide
        found.append(dict(score=round(float(score), 3), centre=c.round(4).tolist(), axis=nx.round(4).tolist(), down=down.round(4).tolist(),
                          tilt=round(float(np.degrees(np.arccos(-down[2]))), 1), yaw=round(float(Y[iy]), 3),
                          f_open=round(float(F[fo]), 3), f_touch=round(float(F[fi]), 3), p_open=round(float(P[to]), 3), p_touch=round(float(P[ti]), 3),
                          push=[round(pushf, 2), round(pusht, 2)], off_mm=round(off * 1000, 1), gaps_mm=[round(of * 1000, 1), round(ot * 1000, 1)], clear_mm=round((table - low) * 1000, 1)))
    print(side, dict(why), "found", len(found), flush=True)
    return sorted(found, key=lambda x: -x["score"])


if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(s, 60000, k) for s in ("left", "right") for k in range(6)]
    with Pool(8) as p:
        r = p.starmap(search, jobs)
    out = {s: sorted(sum((x for j, x in zip(jobs, r) if j[0] == s), []), key=lambda x: -x["score"]) for s in ("left", "right")}
    (ROOT / "tests/out").mkdir(exist_ok=True)
    (ROOT / "tests/out/grips.json").write_text(json.dumps(out))
    for s, g in out.items():
        print(s, len(g), "grips"); [print("  ", x) for x in g[:8]]
        if g: print("   tilt spread", np.percentile([x["tilt"] for x in g], [5, 50, 95]).round())
