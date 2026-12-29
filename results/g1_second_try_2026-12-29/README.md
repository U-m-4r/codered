# G1, second try, 29 December 2026

Same robot, model and test as the [first try](../g1_first_try_2026-12-28/README.md). New: 418 demos instead of 41, made from the same 48 training
clips with every cube moved by up to about 2.5 cm, and 10,000 training steps instead of 5,000.

## Test on the same 30 unseen scenes (12 from our own videos, 18 random)

| Brain | Full sorts | Correct cubes | Cubes lifted | Falls |
|---|---|---|---|---|
| A, NVIDIA's model untrained on this task | 0/30 | 0/90 | 15/90 | 30 |
| B, first try | 0/30 | 2/90 | 11/90 | 5 |
| **B, second try** | 0/30 | **13/90** | 23/90 | 4 |

- **Training on our videos helps:** 14.4 points more correct cubes than A (95 % range +6.7 to +22.2) and 12.2 more than the first try (+3.3 to +21.1).
- **It is not yet reliable:** no scene was fully sorted. 11 of the 13 cubes are in the random scenes, 2 in the scenes from our videos.
- With changed light, table and cube shades: 11/90 cubes and one full sort. Full tables of all tries: [third try](../g1_third_try_2026-12-29/report.md).

## Practice runs

| Practice run, 24 scenes each | Full sorts | Correct cubes |
|---|---|---|
| New random scenes, looks again after 16 moves (chosen) | 1/24 | 8/72 |
| New random scenes, looks again after 8 moves | 0/24 | 3/72 |
| Layouts it was trained on, 16 moves | 0/24 | 20/72 |

Practice scenes are not test scenes; they were used to choose the 16 moves. Even on layouts it was trained on, B misses most cubes: small errors
add up while it moves, and its demos show no second attempts.

| File | What it is |
|---|---|
| `loss.csv`, `run.json` | Training error over time, settings |
| [data_checks.md](data_checks.md) | Checks of the 418 demos |
| [report.md](report.md), `episodes/` | Test report, raw score of every test scene |
| `practice/*.json` | Raw score of every practice scene |
