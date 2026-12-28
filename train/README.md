# Step 6: training

Run inside the GR00T environment. GR00T and its model are expected next to this repo; otherwise set `GR00T_DIR` and `GR00T_BASE`.
```
python train/train.py human        # brain B, our videos
python train/train.py control      # brain C, random plans
python train/report.py             # same settings? frozen parts untouched? loss curves
```
- Settings: `configs/train.yaml`, shared by both brains. Run the same command again to continue after an interruption.
- The checkpoint we test is the last one (step 5000), decided before any testing.
- Training refuses data with test layouts (L49 to L60), missing files, or changed settings in a started run.
- Disk: a full checkpoint is about 23 GB (estimated from the trial), so only the newest is full. Older kept ones are 6.6 GB.
- Trained: the state and action layers, the action model and the top 4 language layers (1.62 of 3.29 billion numbers). Vision and the lower 12 language layers stay NVIDIA's.

Trial on a laptop, with a cut-down GR00T (about 10 minutes per brain on a 6 GB card):
```
python tests/tiny_gr00t.py
python train/train.py human   --base tests/out/tiny_gr00t --config configs/train_tiny.yaml --out tests/out/trainrun
python train/train.py control --base tests/out/tiny_gr00t --config configs/train_tiny.yaml --out tests/out/trainrun
python -m pytest tests/test_training.py tests/test_attention.py
```
Is the full-size model wired up correctly? `python tests/test_base_model.py`. Does a trained brain use its camera? `python tests/test_base_model.py --model CHECKPOINT --data data/lerobot/human`
