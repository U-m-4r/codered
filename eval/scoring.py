"""Referee: turns cube positions over time into a score. Uses the simulator's exact positions, which the brain never gets. Plain numpy."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sim"))
from layout import COLOURS, CUBE, TABLE_TOP, in_bin

REST, LIFTED, LANDED = TABLE_TOP + CUBE / 2, 0.03, 0.015


class Referee:
    """One scene. Call see() for every camera frame."""

    def __init__(self, bins, start, hold_s):
        self.bins = np.array([bins[c] for c in COLOURS])
        self.start, self.hold_s = np.array(start), hold_s
        self.up = [False] * 3
        self.lifts, self.drops, self.wrong = [0] * 3, [0] * 3, [0] * 3
        self.dropped = [False] * 3
        self.retries, self.moved, self.fell = 0, [False] * 3, False
        self.since, self.done_at, self.final = None, None, np.array(start)

    def placed(self, xyz):
        return [bool(in_bin(xyz[i], self.bins[i])) for i in range(3)]

    def see(self, t, xyz, robot_upright=True):
        if self.over:
            return
        xyz = np.asarray(xyz)
        self.final = xyz.copy()
        self.fell |= not robot_upright
        for i in range(3):
            h = xyz[i, 2] - REST
            self.moved[i] |= bool(np.linalg.norm(xyz[i, :2] - self.start[i, :2]) > 0.02)
            if not self.up[i] and h > LIFTED:
                self.up[i] = True
                self.lifts[i] += 1
                self.retries += self.dropped[i]
            elif self.up[i] and h < LANDED:
                self.up[i] = False
                home = [bool(in_bin(xyz[i], b)) for b in self.bins]
                self.wrong[i] += any(home) and not home[i]
                self.dropped[i] = not any(home)
                self.drops[i] += self.dropped[i]
        ok = all(self.placed(xyz)) and not self.fell
        self.since = (t if self.since is None else self.since) if ok else None
        if ok and t - self.since >= self.hold_s:
            self.done_at = self.since

    @property
    def over(self):
        return self.done_at is not None or self.fell

    def result(self):
        ok = self.placed(self.final)
        return dict(success=self.done_at is not None, correct=sum(ok), cubes=dict(zip(COLOURS, ok)), time_s=None if self.done_at is None else round(self.done_at, 2),
                    lifted=sum(n > 0 for n in self.lifts), touched=sum(self.moved), drops=sum(self.drops), retries=self.retries, wrong_bin=sum(self.wrong),
                    off_table=int((self.final[:, 2] < TABLE_TOP - 0.05).sum()), robot_fell=self.fell)
