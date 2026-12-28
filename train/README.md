# Step 6: training

Run inside the GR00T environment. GR00T and its model are expected next to this repo; otherwise set `GR00T_DIR` and `GR00T_BASE`.
```
python train/train.py human        # brain B, our videos
python train/train.py control      # brain C, random plans
python train/report.py             # same settings? frozen parts untouched? loss curves
```
- Settings: `configs/train.yaml`, shared by both brains. Run the same command again to continue after an interruption.
- The checkpoint we test is the last one (step 5000), decided before any testing.
- Training refuses data with test layouts (11, 12), missing files, or changed settings in a started run.
- Disk: a full checkpoint is about 16 GB, so only the newest is full. Older kept ones are 5.4 GB.

Trial on a laptop, with a cut-down GR00T (about 5 minutes per brain):
```
python tests/tiny_gr00t.py
python train/train.py human   --base tests/out/tiny_gr00t --config configs/train_tiny.yaml --out tests/out/trainrun
python train/train.py control --base tests/out/tiny_gr00t --config configs/train_tiny.yaml --out tests/out/trainrun
python -m pytest tests/test_training.py
```
