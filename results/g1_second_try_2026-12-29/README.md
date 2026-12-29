# G1, second try, 29 December 2026

Same robot, model and test as the [first try](../g1_first_try_2026-12-28/README.md). New: 418 demos instead of 41, made from the same 48 training
clips with every cube moved by up to about 2.5 cm, and 10,000 training steps instead of 5,000. The test on the 30 scenes is still running.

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
| `practice/*.json` | Raw score of every practice scene |
