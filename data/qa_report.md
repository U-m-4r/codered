# Training data checks

Made by `dataset/qa_checks.py`.

| Check, per demo | Our videos (B) |
|---|---|
| Listed length, table rows and video frames agree | 41/41 |
| Timestamps rise by exactly 1/20 s | 41/41 |
| Every row has 43 joint positions and 35 commands; walking command 0, hip height constant | 41/41 |
| No missing or infinite numbers | 41/41 |
| Commands lead the measured joints by 0 to 0.5 s, never lag | 41/41 |
| Only the last row is marked as the end | 41/41 |

| Check, whole set | Result | Detail |
|---|---|---|
| Number of demos | ok | 41 |
| Every demo has the same, single instruction | ok | sort the three cubes into the bins of the same colour |
| Row numbers run on without gaps | ok | 33014 rows |
| No demo appears twice | ok | 41 different movements |
| No test layout (49 to 60) in the training data | ok |  |
| No test scene repeats a training scene (worst cube within 2 cm) | ok | closest: test_01 and L22_clip_22, 9.0 cm apart |

Commands lead the measured joints by 0.05 s.
Layouts: 41.
What happened to every clip: `data/provenance.csv`.

**Everything is fine.**
