# Where each brain goes wrong

Made by `eval/failures.py` from the saved scores and cube positions, with the corrected bin rule.

![How far each cube got](failures_steps.png)

![Where the cubes ended](failures_end.png)

## Normal scenes

| Brain | Touched | Lifted | In the right bin | Touched but never lifted | Lifted but not in the right bin | Drops |
|---|---|---|---|---|---|---|
| A: untrained | 22/90 | 0 | 0 | 22 | 0 | 0 |
| B: our videos | 75/90 | 59 | 35 | 16 | 24 | 10 |
| C: random plans | 83/90 | 72 | 49 | 11 | 23 | 7 |

| Brain | In its own bin | In a wrong bin | On a bin's edge or still held | Moved, but left on the table or floor | Still at its start |
|---|---|---|---|---|---|
| A: untrained | 0 | 0 | 0 | 21 | 69 |
| B: our videos | 35 | 9 | 9 | 20 | 17 |
| C: random plans | 49 | 11 | 6 | 14 | 10 |

In the right bin, by colour: B: our videos: red 12, green 11, blue 12; C: random plans: red 17, green 15, blue 17.

- **B: our videos** loses most cubes by lifting them but not getting them into the right bin: 24 of 55 lost. Of the cubes it lifts, 59% end in the right bin. Scenes to watch, wrong bin: test_10, test_12, test_14, test_19, test_23, test_28, test_30.
- **C: random plans** loses most cubes by lifting them but not getting them into the right bin: 23 of 41 lost. Of the cubes it lifts, 68% end in the right bin. Scenes to watch, wrong bin: test_02, test_06, test_12, test_16, test_18, test_22, test_27, test_29, test_30.

## Changed light and colours

| Brain | Touched | Lifted | In the right bin | Touched but never lifted | Lifted but not in the right bin | Drops |
|---|---|---|---|---|---|---|
| A: untrained | 18/90 | 4 | 0 | 14 | 4 | 4 |
| B: our videos | 71/90 | 53 | 29 | 18 | 24 | 10 |
| C: random plans | 86/90 | 79 | 55 | 7 | 24 | 8 |

| Brain | In its own bin | In a wrong bin | On a bin's edge or still held | Moved, but left on the table or floor | Still at its start |
|---|---|---|---|---|---|
| A: untrained | 0 | 0 | 0 | 17 | 73 |
| B: our videos | 29 | 10 | 9 | 22 | 20 |
| C: random plans | 55 | 14 | 6 | 10 | 5 |

In the right bin, by colour: B: our videos: red 10, green 8, blue 11; C: random plans: red 18, green 19, blue 18.

- **A: untrained** loses most cubes by never touching them: 72 of 90 lost. Of the cubes it lifts, 0% end in the right bin. Scenes to watch, wrong bin: none.
- **B: our videos** loses most cubes by lifting them but not getting them into the right bin: 24 of 61 lost. Of the cubes it lifts, 55% end in the right bin. Scenes to watch, wrong bin: test_02, test_07, test_10, test_12, test_19, test_20, test_23, test_28.
- **C: random plans** loses most cubes by lifting them but not getting them into the right bin: 24 of 35 lost. Of the cubes it lifts, 70% end in the right bin. Scenes to watch, wrong bin: test_06, test_10, test_12, test_15, test_16, test_18, test_22, test_24, test_27.

## How to read this
- Touched = the cube moved more than 2 cm at some time. Lifted = its centre rose more than 3 cm.
- The second chart looks only at the end of the test. A cube that was dropped and picked up again counts where it ended.
- A cube put into a wrong bin and one lost on the way are both in "lifted but not in the right bin"; the second chart separates them.
- This shows where cubes are lost, not why.
