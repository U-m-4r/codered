# G1, first try, 28 December 2026

GR00T N1.6 on a Unitree G1, simulation only. Brain B was trained on 41 demos, one per usable training clip.
**B sorted no full scene and 2 of 90 cubes.** Untrained A sorted 0 of 90, so the difference could be chance.

| File | What it is |
|---|---|
| [report.md](report.md) / `report.json` | A and B on the same 30 unseen scenes, then on the same scenes with changed light, table and cube shades |
| [training_report.json](training_report.json) | Training data, time, and how much each part of GR00T changed |
| `loss.csv`, `training_loss.png` | Training error over time |
| `episodes/<brain>_<scenes>.json` | Raw score of every scene, including where each cube ended up |

`base` = A (untouched), `human` = B (our videos). Brain C was not trained on the G1.
12 of the 30 scenes come from our own held-out clips, 18 are random.
Videos and trained brains are too big for git. The second try, with shifted copies of the training clips, is reported separately.
