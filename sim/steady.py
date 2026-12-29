"""Keeps the hands where the plan wants them although the balancing body sways underneath.

A plan's joint angles assume a pelvis that stands still at (0, 0). Here both arms are adjusted a little, all the time, so that the hands
reach the same places in the room from where the pelvis really is. Plain numpy, all copies at once.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parent.parent / "retarget"))
from arm import Robot  # noqa: E402
from layout import JOINTS, PARTS, PELVIS_Z  # noqa: E402


def rot(axis, a):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    s, c = np.sin(a)[:, None, None], np.cos(a)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


class Chain:
    def __init__(self, robot, side):
        self.ids, self.side = [JOINTS.index(n) for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")] + list(range(*PARTS[f"{side}_arm"].indices(99))), side
        self.pre, self.ax, acc = [], [], np.eye(4)
        for j in robot.chain(f"{side}_wrist_yaw_link"):
            acc = acc @ j["A"]
            if j["moves"]:
                assert JOINTS[self.ids[len(self.pre)]] == j["name"], j["name"]
                self.pre.append(acc)
                self.ax.append(j["ax"])
                acc = np.eye(4)
            acc = acc @ j["B"]
        self.post, lim = acc, np.array([robot.joints[JOINTS[i]]["lim"] for i in self.ids[3:]])
        self.lo, self.hi = lim[:, 0] + 0.02, lim[:, 1] - 0.02

    def fk(self, q):
        """(n, 10) angles -> wrist poses in the pelvis frame, and each arm joint's origin and axis."""
        m, o, x = np.broadcast_to(np.eye(4), (len(q), 4, 4)), [], []
        for i, (A, ax) in enumerate(zip(self.pre, self.ax)):
            m = m @ A
            o.append(m[:, :3, 3])
            x.append(m[:, :3, :3] @ ax)
            r = np.zeros((len(q), 4, 4))
            r[:, :3, :3], r[:, 3, 3] = rot(ax, q[:, i]), 1
            m = m @ r
        return m @ self.post, np.stack(o[3:], 1), np.stack(x[3:], 1)


class Steady:
    def __init__(self, n):
        r = Robot("g1", 0.0)
        self.arms, self.d = [Chain(r, s) for s in ("left", "right")], np.zeros((n, 2, 7))
        self.want, self.damp = np.zeros((n, 2, 7)), np.full((n, 2), 0.05)
        self.miss = np.zeros((n, 2))                     # how far each hand is from its place in the room, metres

    def reset(self):
        self.d[:] = 0
        self.want[:], self.damp[:] = 0, 0.05

    @staticmethod
    def off(a, q0, d, p, R, turn=0.06):
        """How far the wrist is off with correction d. turn: metres that one radian of wrong hand angle counts for."""
        m, o, x = a.fk(np.hstack([q0[:, :3], q0[:, 3:] + d]))
        E = R @ m[:, :3, :3].transpose(0, 2, 1)
        e = np.hstack([p - m[:, :3, 3], turn * 0.5 * np.stack([E[:, 2, 1] - E[:, 1, 2], E[:, 0, 2] - E[:, 2, 0], E[:, 1, 0] - E[:, 0, 1]], 1)])
        return m, np.concatenate([np.cross(x, m[:, None, :3, 3] - o), turn * x], 2).transpose(0, 2, 1), e, (e ** 2).sum(1)

    def __call__(self, q, pelvis_xyz, pelvis_R, on=None, rounds=3, most=0.8):
        """q (n, 31): the plan's angles; pelvis: where it really is. -> angles that put the wrists where the plan means them to be."""
        out = np.array(q, float)
        for k, a in enumerate(self.arms):
            q0 = out[:, a.ids]
            goal = a.fk(q0)[0].copy()
            goal[:, 2, 3] += PELVIS_Z                                               # in the room
            Rt = pelvis_R.transpose(0, 2, 1)
            p, R = np.einsum("nij,nj->ni", Rt, goal[:, :3, 3] - pelvis_xyz), Rt @ goal[:, :3, :3]
            d, damp = self.want[:, k].copy(), self.damp[:, k]
            m, J, e, cost = self.off(a, q0, d, p, R)
            for _ in range(rounds):                                                  # steps are taken only if they help: near full stretch a plain solution would throw the hand away
                q = q0[:, 3:] + d
                pull = np.einsum("nji,nj->ni", J, e)                                 # a joint at its limit does not take part if it would have to go further
                J2 = J * ~(((q <= a.lo + 1e-6) & (pull < 0)) | ((q >= a.hi - 1e-6) & (pull > 0)))[:, None]
                step = np.einsum("nji,nj->ni", J2, np.linalg.solve(J2 @ J2.transpose(0, 2, 1) + damp[:, None, None] ** 2 * np.eye(6), e[..., None])[..., 0])
                size = np.abs(step).max(1, keepdims=True)
                new = np.clip(np.clip(d + step * np.minimum(1, 0.3 / np.maximum(size, 1e-9)), -most, most), a.lo - q0[:, 3:], a.hi - q0[:, 3:])
                m2, J_, e_, c_ = self.off(a, q0, new, p, R)
                ok = c_ < cost
                d, cost = np.where(ok[:, None], new, d), np.where(ok, c_, cost)
                J, e = np.where(ok[:, None, None], J_, J), np.where(ok[:, None], e_, e)
                damp[:] = np.clip(np.where(ok, damp * 0.6, damp * 3), 0.01, 0.5)
            self.want[:, k] = d * 0.998                                              # slowly forgets, so that the arm returns to the plan's own posture
            far = np.hypot(pelvis_xyz[:, 0], pelvis_xyz[:, 1]) / 0.25 + np.abs(np.arctan2(pelvis_R[:, 1, 0], pelvis_R[:, 0, 0])) / 0.9
            d = d * np.clip(2 - far, 0, 1)[:, None]                                  # far off its place the robot steps back first, arms as planned
            if on is not None:
                d = d * np.asarray(on)[:, None]
            self.d[:, k] += (d - self.d[:, k]) * 0.07                                # gradual (about 0.3 s), so that arms and legs do not chase each other
            self.miss[:, k] = np.linalg.norm(p - a.fk(np.hstack([q0[:, :3], q0[:, 3:] + self.d[:, k]]))[0][:, :3, 3], axis=1)
            out[:, a.ids[3:]] = q0[:, 3:] + self.d[:, k]
        return out
