# Training data checks

Made by `dataset/qa_checks.py`.

| Check, per demo | Our videos (B) | Random plans (C) |
|---|---|---|
| Listed length, table rows and video frames agree | 44/44 | 44/44 |
| Timestamps rise by exactly 1/20 s | 44/44 | 44/44 |
| Every row has 26 joint positions and 26 commands | 44/44 | 44/44 |
| No missing or infinite numbers | 44/44 | 44/44 |
| Commands lead the measured joints by 0 to 0.5 s, never lag | 44/44 | 44/44 |
| Only the last row is marked as the end | 44/44 | 44/44 |

| Check, whole set | Result | Detail |
|---|---|---|
| Both sets have the same number of demos | ok | 44 and 44 |
| Both sets have the same instruction | ok | sort the three cubes into the bins of the same colour |
| Row numbers run on without gaps | ok | 23844 and 23100 rows |
| No demo appears twice | ok | 88 different movements |
| No test layout (11, 12) in the training data | ok |  |
| No test scene repeats a training scene (worst cube within 2 cm) | ok | closest: test_17 and L03_clip_15, 7.5 cm apart |

Commands lead the measured joints by 0.05 s.
Layouts: 10 for B, 44 for C. Not an error, but B sees less variety.
What happened to every clip: `data/provenance.csv`.

**Everything is fine.**
