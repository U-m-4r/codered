# Test results

## 30 unseen scenes

| Brain | Full sorts | Correct cubes | Cubes lifted | Drops | Retries | Wrong bin | Off the table | Falls | Mean time of full sorts |
|---|---|---|---|---|---|---|---|---|---|
| A: NVIDIA's model, untrained on this task | 0/30 | 0/90 | 15/90 | 8 | 0 | 0 | 7 | 30 | - |
| B: trained on our videos | 0/30 | 2/90 | 11/90 | 9 | 3 | 1 | 1 | 5 | - |

| Change | Full sorts | Correct cubes |
|---|---|---|
| B - A: did training help? | +0.0 points (+0.0 to +0.0) | +2.2 points (+0.0 to +5.6) |

## Same 30 scenes, changed light, table and cube shades

| Brain | Full sorts | Correct cubes | Cubes lifted | Drops | Retries | Wrong bin | Off the table | Falls | Mean time of full sorts |
|---|---|---|---|---|---|---|---|---|---|
| A: NVIDIA's model, untrained on this task | 0/30 | 0/90 | 14/90 | 10 | 0 | 0 | 8 | 30 | - |
| B: trained on our videos | 0/30 | 0/90 | 6/90 | 7 | 4 | 2 | 1 | 8 | - |

| Change | Full sorts | Correct cubes |
|---|---|---|
| B - A: did training help? | +0.0 points (+0.0 to +0.0) | +0.0 points (+0.0 to +0.0) |

Brackets: 95 % range. If it includes 0, the difference could be chance.

## Limits
- Simulation only. Cube weight and friction are assumed.
- The robot stands freely and can fall. Walking and balance come from NVIDIA's Agile policy, the same for every brain, so few falls say nothing about our training.
- To stay in its place at the table, the robot uses its exact body position from the simulator (never cube positions). A real robot would have to estimate it.
- 12 of the 30 scenes come from our own held-out clips, one layout each; the others are random.
- Brain C (random plans) was not trained on the G1. So this shows what training on our videos gives over the untrained model, not that videos are better than other training data.
- The light changes per group of scenes, not per scene.
