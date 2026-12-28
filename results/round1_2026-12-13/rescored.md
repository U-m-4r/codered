# Round counted again with the corrected bin rule

Made by `eval/rescore.py`; the reason is explained there. Old = the count on the day of the test.

## 30 unseen scenes

| Brain | Full sorts, old | Full sorts, new | Correct cubes, old | Correct cubes, new |
|---|---|---|---|---|
| A: NVIDIA's model, untrained on this task | 0/30 | **0/30** | 0/90 | **0/90** |
| B: trained on our videos | 5/30 | **6/30** | 32/90 | **35/90** |
| C: trained on random plans | 11/30 | **12/30** | 48/90 | **49/90** |

| Change, new count | Full sorts | Correct cubes |
|---|---|---|
| B - A: did training help? | +20.0 points (+6.7 to +33.3) | +38.9 points (+25.6 to +52.2) |
| B - C: did our videos help? | -20.0 points (-40.0 to +0.0) | -15.6 points (-33.3 to +2.2) |

## Same 30 scenes, changed light, table and cube shades

| Brain | Full sorts, old | Full sorts, new | Correct cubes, old | Correct cubes, new |
|---|---|---|---|---|
| A: NVIDIA's model, untrained on this task | 0/30 | **0/30** | 0/90 | **0/90** |
| B: trained on our videos | 1/30 | **2/30** | 28/90 | **29/90** |
| C: trained on random plans | 12/30 | **12/30** | 55/90 | **55/90** |

| Change, new count | Full sorts | Correct cubes |
|---|---|---|
| B - A: did training help? | +6.7 points (+0.0 to +16.7) | +32.2 points (+21.1 to +43.3) |
| B - C: did our videos help? | -33.3 points (-53.3 to -13.3) | -28.9 points (-46.7 to -11.1) |

Brackets: 95 % range. If it includes 0, the difference could be chance.

## Cubes that were missed before
- human, test, test_09: green -> now a full sort
- human, test, test_20: red and green
- control, test, test_20: green -> now a full sort
- human, changed, test_17: blue -> now a full sort

Video check, 28 Dec 2026: in all four scenes the cubes lie still in their bins for at least the last 6 seconds and no hand touches them.
