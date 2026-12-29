# Test results

## 30 unseen scenes

| Brain | Full sorts | Correct cubes | Cubes lifted | Drops | Retries | Wrong bin | Off the table | Falls | Mean time of full sorts |
|---|---|---|---|---|---|---|---|---|---|
| A: NVIDIA's model, untrained on this task | 0/30 | 0/90 | 15/90 | 8 | 0 | 0 | 7 | 30 | - |
| B: trained on our videos | 0/30 | 2/90 | 11/90 | 9 | 3 | 1 | 1 | 5 | - |
| B, second try: more recordings of the same videos | 0/30 | 13/90 | 23/90 | 8 | 2 | 0 | 2 | 4 | - |
| B, third try: trained on, with cubes moved further | 1/30 | 10/90 | 31/90 | 15 | 4 | 4 | 4 | 4 | 32.5 s |

| Change | Full sorts | Correct cubes |
|---|---|---|
| B - A: did training help? | +0.0 points (+0.0 to +0.0) | +2.2 points (+0.0 to +5.6) |
| B second try - A: did training help? | +0.0 points (+0.0 to +0.0) | +14.4 points (+6.7 to +22.2) |
| B second try - B first try | +0.0 points (+0.0 to +0.0) | +12.2 points (+3.3 to +21.1) |
| B third try - A: did training help? | +3.3 points (+0.0 to +10.0) | +11.1 points (+3.3 to +21.1) |
| B third try - B second try | +3.3 points (+0.0 to +10.0) | -3.3 points (-12.2 to +5.6) |

## Same 30 scenes, changed light, table and cube shades

| Brain | Full sorts | Correct cubes | Cubes lifted | Drops | Retries | Wrong bin | Off the table | Falls | Mean time of full sorts |
|---|---|---|---|---|---|---|---|---|---|
| A: NVIDIA's model, untrained on this task | 0/30 | 0/90 | 14/90 | 10 | 0 | 0 | 8 | 30 | - |
| B: trained on our videos | 0/30 | 0/90 | 6/90 | 7 | 4 | 2 | 1 | 8 | - |
| B, second try: more recordings of the same videos | 1/30 | 11/90 | 20/90 | 6 | 1 | 0 | 4 | 1 | 37.6 s |
| B, third try: trained on, with cubes moved further | 0/30 | 14/90 | 28/90 | 12 | 5 | 0 | 4 | 4 | - |

| Change | Full sorts | Correct cubes |
|---|---|---|
| B - A: did training help? | +0.0 points (+0.0 to +0.0) | +0.0 points (+0.0 to +0.0) |
| B second try - A: did training help? | +3.3 points (+0.0 to +10.0) | +12.2 points (+4.4 to +22.2) |
| B second try - B first try | +3.3 points (+0.0 to +10.0) | +12.2 points (+4.4 to +22.2) |
| B third try - A: did training help? | +0.0 points (+0.0 to +0.0) | +15.6 points (+7.8 to +24.4) |
| B third try - B second try | -3.3 points (-10.0 to +0.0) | +3.3 points (-6.7 to +13.3) |

Brackets: 95 % range. If it includes 0, the difference could be chance.

## Limits
- Simulation only. Cube weight and friction are assumed.
- The robot stands freely and can fall. Walking and balance come from NVIDIA's Agile policy, the same for every brain, so few falls say nothing about our training.
- To stay in its place at the table, the robot uses its exact body position from the simulator (never cube positions). A real robot would have to estimate it.
- 12 of the 30 scenes come from our own held-out clips, one layout each; the others are random.
- Brain C (random plans) was not trained on the G1. So this shows what training on our videos gives over the untrained model, not that videos are better than other training data.
- The light changes per group of scenes, not per scene.
