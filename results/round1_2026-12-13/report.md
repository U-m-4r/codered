# Test results

## 30 unseen scenes

| Brain | Full sorts | Correct cubes | Cubes lifted | Drops | Retries | Wrong bin | Off the table | Falls | Mean time of full sorts |
|---|---|---|---|---|---|---|---|---|---|
| A: NVIDIA's model, untrained on this task | 0/30 | 0/90 | 0/90 | 0 | 0 | 0 | 0 | 0 | - |
| B: trained on our videos | 5/30 | 32/90 | 59/90 | 10 | 4 | 5 | 0 | 0 | 36.4 s |
| C: trained on random plans | 11/30 | 48/90 | 72/90 | 7 | 1 | 9 | 0 | 0 | 34.1 s |

| Change | Full sorts | Correct cubes |
|---|---|---|
| B - A: did training help? | +16.7 points (+3.3 to +30.0) | +35.6 points (+22.2 to +48.9) |
| B - C: did our videos help? | -20.0 points (-40.0 to +0.0) | -17.8 points (-36.7 to +0.0) |
| C - A | +36.7 points (+20.0 to +53.3) | +53.3 points (+38.9 to +67.8) |

## Same 30 scenes, changed light, table and cube shades

| Brain | Full sorts | Correct cubes | Cubes lifted | Drops | Retries | Wrong bin | Off the table | Falls | Mean time of full sorts |
|---|---|---|---|---|---|---|---|---|---|
| A: NVIDIA's model, untrained on this task | 0/30 | 0/90 | 4/90 | 4 | 0 | 0 | 0 | 0 | - |
| B: trained on our videos | 1/30 | 28/90 | 53/90 | 10 | 5 | 8 | 2 | 0 | 24.1 s |
| C: trained on random plans | 12/30 | 55/90 | 79/90 | 8 | 4 | 9 | 0 | 0 | 37.4 s |

| Change | Full sorts | Correct cubes |
|---|---|---|
| B - A: did training help? | +3.3 points (+0.0 to +10.0) | +31.1 points (+21.1 to +42.2) |
| B - C: did our videos help? | -36.7 points (-56.7 to -16.7) | -30.0 points (-47.8 to -12.2) |
| C - A | +40.0 points (+23.3 to +56.7) | +61.1 points (+47.8 to +73.3) |

Brackets: 95 % range. If it includes 0, the difference could be chance.

## Limits
- Simulation only. Cube weight and friction are assumed.
- The robot's base is fixed in place, so it cannot fall. Zero falls is not a result about balance.
- 4 of the 30 scenes come from our own held-out clips (2 layouts); 26 are random, like the plans brain C was trained on. That favours C, not B.
- The light changes per group of scenes, not per scene.
