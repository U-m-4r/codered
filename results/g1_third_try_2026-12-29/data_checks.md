# Training data checks

Made by `dataset/qa_checks.py`.

| Check, per demo | Our videos, cubes moved a little or further (B, third try) |
|---|---|
| Listed length, table rows and video frames agree | 758/758 |
| Timestamps rise by exactly 1/20 s | 758/758 |
| Every row has 43 joint positions and 35 commands; walking command 0, hip height constant | 758/758 |
| No missing or infinite numbers | 758/758 |
| Commands lead the measured joints by 0 to 0.5 s, never lag | 758/758 |
| Only the last row is marked as the end | 758/758 |

| Check, whole set | Result | Detail |
|---|---|---|
| Number of demos | ok | 758 |
| Every demo has the same, single instruction | ok | sort the three cubes into the bins of the same colour |
| Row numbers run on without gaps | ok | 578092 rows |
| No demo appears twice | ok | 758 different movements |
| No test layout (49 to 60) in the training data | ok |  |
| No test scene repeats a training scene (worst cube within 2 cm) | ok | closest: test_03 and L02_clip_02_s13, 6.3 cm apart |

Commands lead the measured joints by 0.05 s.
Layouts: 48.
What happened to every clip: `data/provenance.csv`.

**Everything is fine.**
