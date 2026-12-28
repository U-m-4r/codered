# Training data checks

Made by `dataset/qa_checks.py`.

| Check, per demo | Our videos (B) | Random plans (C) |
|---|---|---|
| Listed length, table rows and video frames agree | 46/46 | 46/46 |
| Timestamps rise by exactly 1/20 s | 46/46 | 46/46 |
| Every row has 29 joint positions and 29 commands, the 3 waist ones 0 | 46/46 | 46/46 |
| No missing or infinite numbers | 46/46 | 46/46 |
| Commands lead the measured joints by 0 to 0.5 s, never lag | 46/46 | 46/46 |
| Only the last row is marked as the end | 46/46 | 46/46 |

| Check, whole set | Result | Detail |
|---|---|---|
| Both sets have the same number of demos | ok | 46 and 46 |
| Every demo of both sets has the same, single instruction | ok | sort the three cubes into the bins of the same colour |
| Row numbers run on without gaps | ok | 25628 and 24723 rows |
| No demo appears twice | ok | 92 different movements |
| No test layout (49 to 60) in the training data | ok |  |
| No test scene repeats a training scene (worst cube within 2 cm) | ok | closest: test_01 and rand_043, 7.3 cm apart |

Commands lead the measured joints by 0.05 s.
Layouts: 46 for B, 46 for C.
What happened to every clip: `data/provenance.csv`.

**Everything is fine.**
