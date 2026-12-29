# G1, third try, 29 December 2026

Training continued from the [second try](../g1_second_try_2026-12-29/README.md) for 5,000 more steps on 758 demos: its 418, plus 340 new ones with the cubes
moved further (up to about 11 cm). All come from the same 48 training clips. Same robot, same test, same settings.

| Brain, same 30 unseen scenes | Full sorts | Correct cubes | Falls | Changed looks: full sorts | Changed looks: cubes |
|---|---|---|---|---|---|
| A, NVIDIA's model untrained on this task | 0/30 | 0/90 | 30 | 0/30 | 0/90 |
| B, first try (41 demos) | 0/30 | 2/90 | 5 | 0/30 | 0/90 |
| B, second try (418 demos) | 0/30 | 13/90 | 4 | 1/30 | 11/90 |
| B, third try (758 demos) | 1/30 | 10/90 | 4 | 0/30 | 14/90 |

- **Training on our videos helps, in both tests:** the third try places 11.1 points more cubes than A (95 % range +3.3 to +21.1), and 15.6 more with changed looks (+7.8 to +24.4).
- **The third try is not better than the second:** 24 of 180 cubes each over both tests. It lifts more cubes (31 against 23 of 90) but also drops more (15 against 8).
- **Still unreliable:** one full sort in 30 scenes. In the 12 scenes from our own held-out clips it got no cube right; all 10 are in the random scenes.
- Recording was stopped after three of four groups to save time, so the last layouts have few or none of the new demos. No practice run was made.
- The data check stopped on a wrong path before training and was run right after it: everything is fine ([data_checks.md](data_checks.md)).

| File | What it is |
|---|---|
| [report.md](report.md), `report.json` | All tries side by side, with ranges |
| `episodes/` | Raw score of every test scene |
| `loss.csv`, `run.json` | Training error over time, settings |
