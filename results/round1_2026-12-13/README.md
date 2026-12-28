# Round 1 results, 13 December 2026

First full run on a rented A40. GR00T N1.5, robot GR1T2 with a fixed base, simulation only.

| File | What it is |
|---|---|
| [report.md](report.md) / `report.json` | A, B and C on the same 30 unseen scenes, then on the same scenes with changed light, table and cube shades |
| [training_report.json](training_report.json) | Were B and C trained the same way? How much did each part of GR00T change? |
| `training_loss.png` | Loss curves of both training runs |
| `episodes/<brain>_<scenes>.json` | Raw score of every scene, including where each cube ended up |

`base` = A (untouched), `human` = B (our videos), `control` = C (random plans).
Videos and trained brains are too big for git.
