"""Step 6: fine-tune GR00T N1.5 on one of our two datasets, with NVIDIA's own training script.  Run in the GR00T environment.

  python train/train.py human        -> outputs/human      (brain B)
  python train/train.py control      -> outputs/control    (brain C)

All settings come from configs/train.yaml and are the same for both. Run the same command again after an interruption: it
continues from the last complete checkpoint, or does nothing if the run had finished.
NVIDIA's script is not changed. Around it we add: checks on the data, a record of the run (run.json), and small checkpoints
(a full one is about 16 GB, so only the newest keeps what is needed to continue).
"""
import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

from gr00t_env import BASE, GR00T, NO_FLASH, use_sdpa
import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import TrainerCallback
import gr00t_finetune as nv

ROOT = Path(__file__).resolve().parent.parent
TEST_CLIPS = yaml.safe_load((ROOT / "configs/split.yaml").read_text(encoding="utf8"))["test_clips"]
TEST_LAYOUTS = {f.name[:3] for c in TEST_CLIPS for f in (ROOT / "data/extracted").glob(f"L*_clip_{c:02d}.json")}


def check_data(path):
    """No test layouts, the size it claims to be, and a fingerprint of every file."""
    if not TEST_LAYOUTS:
        sys.exit("STOP: data/extracted is missing, so the test layouts cannot be checked")
    eps = [json.loads(x) for x in (path / "meta/episodes.jsonl").read_text().splitlines()]
    layouts = sorted({e["layout_id"] for e in eps})
    if bad := TEST_LAYOUTS & set(layouts) or {e["source_id"] for e in eps if e["source_id"][:3] in TEST_LAYOUTS}:
        sys.exit(f"STOP: test layouts in the training data: {bad}")
    files = sorted(f for f in path.rglob("*") if f.is_file() and f.name != "stats.json")          # GR00T writes stats.json itself
    n = len([f for f in files if f.suffix == ".parquet"]), len([f for f in files if f.suffix == ".mp4"])
    if n != (len(eps), len(eps)):
        sys.exit(f"STOP: {len(eps)} demos listed but {n[0]} data files and {n[1]} videos found")
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(path).as_posix().encode() + f.read_bytes())
    return dict(path=path.name, demos=len(eps), frames=sum(e["length"] for e in eps), layouts=len(layouts), sha256=h.hexdigest())


def git(where):
    r = subprocess.run(["git", "-C", str(where), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def saved(ck):
    """The last files written to a checkpoint are there, so the weights are complete."""
    return all((ck / f).exists() for f in ("trainer_state.json", "experiment_cfg/metadata.json"))


def can_continue(ck):
    return saved(ck) and all((ck / f).exists() for f in ("optimizer.pt", "scheduler.pt"))


def steps(out):
    return sorted(((int(p.name.split("-")[1]), p) for p in out.glob("checkpoint-*") if p.name.split("-")[1].isdigit()), key=lambda x: x[0])


def slim(ck):
    """Full checkpoint -> weights only, 16 bit like NVIDIA's own file. The full files go only after the small one is complete."""
    if not (ck / "optimizer.pt").exists():
        return
    index = ck / "model.safetensors.index.json"                 # present while the weights are still NVIDIA's several files
    tensors, old = {}, sorted(ck.glob("model-*.safetensors")) if index.exists() else [ck / "model.safetensors"]
    for f in old:
        with safe_open(f, "pt") as s:
            for k in s.keys():
                t = s.get_tensor(k)
                tensors[k] = t.to(torch.bfloat16) if t.is_floating_point() else t
    tmp = ck / "slim.tmp"
    save_file(tensors, tmp, metadata={"format": "pt"})
    del tensors
    gc.collect()
    tmp.replace(ck / "model.safetensors")
    for f in [index, *ck.glob("model-*.safetensors"), *ck.glob("rng_state*"), ck / "scheduler.pt", ck / "optimizer.pt"]:
        f.unlink(missing_ok=True)


def tidy(out, keep, finished=False):
    """Newest checkpoint stays complete while training; older ones shrink if listed in keep_steps, else go."""
    all_ = steps(out)
    for n, ck in all_ if finished else all_[:-1]:
        if n in keep or (finished and n == all_[-1][0]):
            slim(ck)
        else:
            shutil.rmtree(ck)


class Tidy(TrainerCallback):
    def __init__(self, out, keep, stop_after):
        self.out, self.keep, self.stop_after, self.t = out, keep, stop_after, None

    def on_step_end(self, args, state, control, **k):
        if self.stop_after and state.global_step >= self.stop_after:
            control.should_training_stop = True
        if state.global_step == self.first + 10:
            self.t = time.time()
        if self.t and state.global_step == self.first + 60:
            s = (time.time() - self.t) / 50
            print(f"\n[time] {s:.2f} s per step, about {s * (state.max_steps - state.global_step) / 3600:.1f} h left, "
                  f"most GPU memory used {torch.cuda.max_memory_allocated() / 1e9:.1f} GB\n", flush=True)

    def on_train_begin(self, args, state, control, **k):
        self.first = state.global_step

    def on_save(self, args, state, control, **k):
        tidy(self.out, self.keep)
        with open(self.out / "loss.csv", "w") as f:
            f.write("step,loss,learning_rate,grad_norm\n")
            f.writelines(f"{r['step']},{r['loss']},{r['learning_rate']},{r.get('grad_norm', '')}\n" for r in state.log_history if "loss" in r)


class Runner(nv.TrainRunner):
    def __init__(self, model, out, keep, stop_after, **k):
        super().__init__(model=use_sdpa(model), **k)
        self.trainer.add_callback(Tidy(out, keep, stop_after))             # after NVIDIA's callback, which completes the checkpoint folder

    def train(self):
        self.trainer.train(resume_from_checkpoint=self.resume_from_checkpoint)          # without NVIDIA's extra full-size copy at the end
        self.trainer.save_state()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("brain", choices=["human", "control"])
    p.add_argument("--out", type=Path, default=Path(os.environ.get("OUTPUT_DIR", ROOT / "outputs")))
    p.add_argument("--config", type=Path, default=ROOT / "configs/train.yaml")
    p.add_argument("--base", default=BASE)
    p.add_argument("--stop_after", type=int, help="stop early at this step, to test an interruption")
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf8"))
    out = a.out / a.brain
    out.mkdir(parents=True, exist_ok=True)
    keep = set(cfg.pop("keep_steps")) | {cfg["max_steps"]}
    data = check_data(ROOT / "data/lerobot" / a.brain)
    print("[data]", data)

    run = dict(brain=a.brain, data=data, settings={**cfg, "seed": 42}, base=Path(a.base).name, config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
               gr00t_commit=git(GR00T), our_commit=git(ROOT), torch=torch.__version__, python=platform.python_version(),
               gpu=torch.cuda.get_device_name(0), attention="sdpa" if NO_FLASH else "flash", started=time.strftime("%Y-%m-%d %H:%M:%S"))
    if (out / "run.json").exists():
        old = json.loads((out / "run.json").read_text())
        if changed := [k for k in ("data", "settings", "base", "gr00t_commit") if old[k] != run[k]]:
            sys.exit(f"STOP: {out} was started with different {changed}. Use another --out folder.")
        if old.get("finished"):
            return print(f"{out} is already finished.")
        run = {**old, "resumed": old.get("resumed", []) + [run["started"]]}
    (out / "run.json").write_text(json.dumps(run, indent=2))

    def complete():
        return bool(steps(out)) and steps(out)[-1][0] == cfg["max_steps"] and saved(steps(out)[-1][1])

    while steps(out) and not complete() and not can_continue(steps(out)[-1][1]):
        ck = steps(out)[-1][1]
        print(f"[resume] removing {ck.name}: it cannot be continued from (cut off while saving)")
        shutil.rmtree(ck)

    official = nv.TrainingArguments

    def arguments(**k):
        k["save_total_limit"] = None                            # Tidy decides what stays
        if not k["dataloader_num_workers"]:
            k["dataloader_prefetch_factor"] = None
        return official(**k)
    nv.TrainingArguments = arguments
    nv.TrainRunner = partial(Runner, out=out, keep=keep, stop_after=a.stop_after)

    t = time.time()
    if not complete():
        nv.main(nv.ArgsConfig(dataset_path=[str(ROOT / "data/lerobot" / a.brain)], output_dir=out.as_posix(), base_model_path=a.base, resume=bool(steps(out)), **cfg))
    run["hours"] = round(run.get("hours", 0) + (time.time() - t) / 3600, 2)
    if complete():
        tidy(out, keep, finished=True)
        run["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        run["gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        print(f"[done] {out / ('checkpoint-%d' % cfg['max_steps'])}  ({run['hours']} h)")
    (out / "run.json").write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
