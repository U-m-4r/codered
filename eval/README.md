# Step 7: testing A, B and C

```
python eval/make_layouts.py     # once: the fixed test scenes -> data/eval_layouts.json (already done, do not redo after training)
python eval/run_all.py          # A, B, C on 30 unseen scenes, then the same 30 with changed light, table and cube shades
python eval/report.py           # -> outputs/eval/report.md
python eval/failures.py outputs/eval   # where do cubes get lost? charts and tables (laptop environment)
```
`run_all.py` switches between the GR00T and Isaac environments itself (expected next to this repo; otherwise set `GR00T_HOME` and `ISAAC_HOME`, or on Linux `GR00T_PYTHON` and `ISAAC_PYTHON`). Run it again after an interruption.

- The brain gets one camera picture, its own joint angles and the instruction. `eval/serve.py` refuses anything else. Cube positions go only to the referee (`eval/scoring.py`).
- Full sort: all three cubes rest in their own bins, flat or tilted, for 1 s within 75 s of arriving at the table. Settings: `configs/eval.yaml`, fixed before any brain was scored.
- Same scenes, seeds and group size for every brain. Use `--scenes tuning` (6 other scenes) to try settings, never the test scenes.
- Each scene starts with the G1 walking to the table (NVIDIA's Agile policy, the same for every brain). GR00T takes over there. The robot can fall; falls are counted.

Bin rule: round 1 missed cubes that lay tilted in their bin. `python eval/rescore.py results/round1_2026-12-13` counts it again and shows old and new side by side.

Checks of the test itself:
- `tests/test_scoring.py`: the referee's rules.
- `tests/oracle_server.py` + `sim/evaluate.py --brain oracle --port 5556`: known-good movements through the same path scored 30/30.
