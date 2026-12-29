# Human Video → Humanoid Skill Adaptation

**Code Red 2026 · Track 4 · Problem Statement 2 · Sponsor: XP Robotics**
Stack: NVIDIA Isaac Sim · Isaac Lab · GR00T N1.6 (round 1: N1.5)

We film people sorting colored cubes into bins with a phone, extract the task from those videos with computer vision,
turn it into physically valid robot movements in Isaac Sim, and fine-tune NVIDIA's pretrained GR00T model on the recordings.
The robot is a **Unitree G1 that walks to the table, keeps its balance and sorts**. Everything here runs in simulation.

**The idea:** the video tells the robot *what* to do (which cube, which bin, in what order). The simulator works out *how* this robot's own arms can do it.

> 📄 Full documents: [Problem statement explained](docs/Track4_PS2_Explained.pdf) · [MVP implementation plan](docs/Track4_PS2_MVP_Implementation_Plan.pdf)

---

## Contents
1. [What we built](#1-what-we-built)
2. [Quick start (laptop)](#2-quick-start-laptop)
3. [What runs where](#3-what-runs-where)
4. [Pipeline overview](#4-pipeline-overview)
5. [Repository layout](#5-repository-layout)
6. [Stage-by-stage implementation](#6-stage-by-stage-implementation)
7. [Evaluation](#7-evaluation)
8. [From GR00T N1.5 to N1.6](#8-from-gr00t-n15-to-n16)
9. [The robot in a warehouse](#9-the-robot-in-a-warehouse)
10. [Value, business model and scalability](#10-value-business-model-and-scalability)
11. [Rules we follow](#11-rules-we-follow)
12. [Team](#12-team)
13. [GPU pod (RunPod) setup](#13-gpu-pod-runpod-setup)
14. [Risks and next steps](#14-risks-and-next-steps)

---

## 1. What we built

### What the robot sorts
- **Core task, three cubes:** red, green and blue, each into the bin of its color. This is what GR00T is trained and tested on.
- **Extension, four cubes:** with a fourth, yellow cube the G1 sorts **all 4 of 4 cubes**, using both hands, the way a person does it in our own video.
  This is a movement planned from that one video and replayed in real physics. GR00T has not been trained on four cubes.

### How the Unitree G1 works
1. **Walks in.** The robot starts a short way from the table. NVIDIA's Agile policy (it comes with Isaac Lab, we did not train it) moves the legs, walks it to the table and keeps it balanced. The robot stands freely and can fall.
2. **Looks.** GR00T gets the picture of the robot's head camera, the robot's own joint positions and one written instruction. It never gets the positions of the cubes.
3. **Plans a short piece.** GR00T answers with the next moves of the waist, both arms and the three-finger hands.
4. **Acts and looks again.** The robot carries out these moves, then takes a new picture, until the cubes are sorted or the time is up.
5. **Stays steady.** Two small helpers correct the arms for the sway of the body and step the robot back to its place if it drifts.

### Where to find each deliverable

| Asked for in PS-2 | Where |
|---|---|
| Video-to-robot pipeline, camera and table transforms | [vision/](vision), [retarget/](retarget), `configs/camera_table.yaml`, `configs/retarget.yaml` |
| Which video each training demo comes from | [data/provenance.csv](data/provenance.csv) for the first G1 set; demos of the later sets carry the name of their clip |
| Data checks | [data/qa_report.md](data/qa_report.md) |
| Adapted model: training log and settings | `loss.csv` and `run.json` in each folder of [results/](results) (the model files are too large for git) |
| Autonomous test runs, falls, drops, times | [eval/](eval/README.md), raw scores in [results/](results) |
| Before/after comparison and ablation | [results/](results), explained in [section 7](#7-evaluation) |
| Exact versions | [configs/versions.yaml](configs/versions.yaml) |

---

## 2. Quick start (laptop)

Windows + PowerShell. Everything installs **inside the repo folder** (`tools\`, `cache\`, `.venv\`, `models\`), nothing system-wide.
Clone it on whichever drive has space.

```powershell
git clone https://github.com/U-m-4r/codered.git
cd codered
.\setup.ps1          # one time: uv, Python 3.11, packages, MediaPipe hand model
. .\activate.ps1     # every new terminal
```

Moved or renamed the folder? Run `.\setup.ps1` again; it repairs the environment.

Add a package (env active): `uv pip install <package>` and add it to `requirements-laptop.txt`.

If PowerShell blocks scripts: `Set-ExecutionPolicy -Scope Process Bypass` (current window only).

### Run steps 2 and 3
Put the recordings in `data/raw_videos/` (named `L03_clip_03.mp4`; they are not in git), then with the env active:
```powershell
python vision\calibrate_table.py            # focal length, once per camera setup
python vision\extract_clip.py               # videos -> data/extracted/*.json + debug videos
python vision\summarise.py                  # qa_summary.csv, rejections.csv
python retarget\random_plans.py             # brain C's plans -> data/control_plans/
python retarget\plan_to_waypoints.py        # plans -> data/waypoints/ (about 15 min)
python retarget\summarise.py                # checks motion between waypoints, summary, path plots
```
Settings: `configs/camera_table.yaml` (measurements), `configs/split.yaml` (train/test split), `configs/retarget.yaml` (robot, scaling, grip, limits).

Things to know:
- **Robot: Unitree G1 with three-finger hands, free to fall.** NVIDIA's Agile policy (it comes with Isaac Lab, we did not train it) moves the legs: it walks the robot to the table and keeps it balanced. Our plans, and later GR00T, move the waist, arms and hands.
- While it sorts, two small helpers run for every brain alike: `sim/steady.py` shifts the arm joints so that the hands stay in place although the body sways, and the robot steps back to its place if it drifts. GR00T sees and commands the arms as if the body stood still.
- **Limitation:** these helpers and the walk use the body's exact position from the simulator (never cube positions, and GR00T never gets it). A real robot would have to estimate it.
- The robot starts 1.1 to 1.6 m from the table. The walk itself is not learned from our videos.
- The table layout is scaled to **63 % front to back and 85 % side to side** to fit the robot's reach.
- The grip (`configs/grips_g1.json`) was picked from about 17,000 computed ones: 8 finalists were tried in the simulator. The right hand mirrors the left.
- Lift height is **estimated from the cube's apparent size** (a few cm accuracy), so it is no longer a pure guess.
- Table coordinates are left-handed; `retarget/real2sim.py` converts them.

### Run steps 4 and 5
Needs Isaac Sim + Isaac Lab. Nothing depends on a drive letter: put `isaacsim` (and `gr00t16`) in the same folder as this repo, or set `ISAAC_HOME` (and `GR00T_HOME`) to where they are. Exact versions: [configs/versions.yaml](configs/versions.yaml).
```powershell
sim\run.ps1 replay.py --kind human            # physics only: does the robot really sort the cubes?
sim\run.ps1 record.py --kind human --max_envs 6
python dataset\to_lerobot.py                 # laptop env: -> data/lerobot/human
python train\ranges.py                       # GR00T env: joint ranges of our demos
python dataset\provenance.py                 # laptop env: which video did each demo come from? -> data/provenance.csv
python dataset\qa_checks.py                  # laptop env: is the data sound? -> data/qa_report.md
python tests\test_dataset_loads.py           # GR00T env: does GR00T read them?
```
- Recording runs on an RTX 4050 laptop (6 GB) with other apps closed. Finished demos are skipped if you restart.
- Only demos with all 3 cubes in the right bins are kept. Per-demo physics results: `data/waypoints/sim_check_*.json`.
- The 60 clips have one layout each: 48 for training, 12 for testing only.
- Test layout L50 was filmed with red and green swapped compared with its card. We use what the video shows.
- The cube's weight (80 g) and friction are assumed, not measured.

**Laptop stack:** Python 3.11 · opencv-contrib-python 5.1 (with `cv2.aruco`) · mediapipe 1.3 · numpy · scipy · pandas · pyarrow · h5py · matplotlib · pyyaml · tqdm.

> ⚠️ mediapipe 1.x removed the old `mp.solutions.hands` API most tutorials use.
> Use the Tasks API: `mediapipe.tasks.python.vision.HandLandmarker` with `models/hand_landmarker.task`.

---

## 3. What Runs Where

| Work | Where |
|---|---|
| Recording demos, video processing, cube/bin detection, hand tracking, phase segmentation, table homography | **Laptop** (any GPU, even CPU) |
| Retargeting math, dataset conversion, QA, metrics and report scripts | **Laptop** (write + unit-test) |
| Isaac Sim scene, trajectory generation and validation, demo recording | **Laptop** (RTX 4050, 6 GB, other apps closed) |
| GR00T fine-tuning, closed-loop evaluation | **Rented GPU** (A40 / RTX A6000 on RunPod) |

Isaac Sim needs an RTX GPU with RT cores, ≥ 8–16 GB VRAM and ≥ 32 GB RAM; GR00T fine-tuning needs ~24 GB+ VRAM.
**Never** use A100 / H100 / H200 / B200 for Isaac Sim (no RT cores / unsupported).

---

## 4. Pipeline overview

```
Human clips (phone, tripod, ArUco-marked table)
   │  vision/        detect cubes/bins/hands · phases · homography → clip_XXX.json
   ▼
Task plans: cube→bin goals, pick order, end-effector path (table coords)
   │  retarget/      table coords → sim coords · waypoints per pick
   ▼
Isaac Sim robot trajectories (IK + grasp), validated, rejections logged
   │  sim/  dataset/ record → GR00T LeRobot format · QA · provenance
   ▼
GR00T fine-tune:  Policy B (our videos)  ·  Policy C (random plans, round 1)
   │  train/
   ▼
Closed-loop evaluation of A (untrained) / B / C on the same held-out scenes
      eval/          metrics · percentage-point changes · videos · report
```

**Key idea — valid conversion:** the human provides the *intent and plan* (layout, goals, order, path shape, timing).
The simulator + IK provide *physically valid robot actions*. Human wrist motion is **never** relabeled as robot joint actions.

---

## 5. Repository layout

```
codered/
├── setup.ps1 / activate.ps1   # laptop env (installs into the repo folder)
├── requirements-laptop.txt
├── configs/
│   ├── versions.yaml          # pinned Isaac Sim / Isaac Lab / GR00T revisions
│   ├── camera_table.yaml      # marker IDs, table size, cube size
│   └── retarget.yaml          # real→sim transform, lift height, grasp offsets
├── data/                      # big files NOT in git (backed up to HF / Drive)
│   ├── raw_videos/            # clip_001.mp4 ...
│   ├── extracted/             # clip_001.json ...
│   ├── sim_episodes/          # mp4 + npz per demo, results.json
│   └── lerobot/               # human/ and control/ datasets
├── vision/                    # calibrate_table · detect_cubes_bins · track_hands · segment_phases · extract_clip
├── retarget/                  # real2sim · arm (IK + hand) · plan_to_waypoints · random_plans · grip search
├── sim/                       # scene · layout · replay (physics check) · record (camera demos) · grip tests
├── dataset/                   # to_lerobot · provenance · qa_checks
├── train/                     # train (B and C, same settings) · report
├── eval/                      # make_layouts · run_all · serve · scoring · report
├── results/                   # scores of each finished round, no videos or checkpoints
├── pod/                       # setup · check · run · copy, with exact Linux package versions; film/ = live Isaac Sim window in a browser
└── docs/                      # PS explainer + implementation plan (PDF)
```

---

## 6. Stage-by-stage implementation

### Stage 1 — Recording demos
- Table with a marked work rectangle (e.g. 60 × 40 cm) and **4 ArUco markers** (`DICT_4X4_50`) at the corners. Record the exact size in `configs/camera_table.yaml`.
- 3 identical-size cubes (red/green/blue, e.g. 5 cm) and 3 bins or colored receiving zones.
- Phone on a tripod, third-person, ~45–60° down, 1080p30, even light, plain table.
- Per clip: hands out of frame ~1 s → sort all 3 cubes one at a time → hands out ~1 s.
- Vary layouts; log `clip_id, layout_id, pick order, notes`. **Hold out some layouts for testing only.**
- Final set: 60 clips, one layout each. The 12 test layouts are never used for training.

### Stage 2 — Vision extraction (`vision/`)
| Step | Method |
|---|---|
| Table calibration | Detect 4 ArUco markers → homography **H** (pixels → table cm). Resolves scale. |
| Cubes & bins | HSV thresholds → contour → centroid; track over time; interpolate short occlusions. |
| Hands | MediaPipe HandLandmarker; contact point = thumb/index midpoint → table coords; smooth (Savitzky–Golay). |
| Phases | Approach (hand→cube distance shrinking) · Grasp (distance < threshold, cube about to move) · Lift/Transfer (cube moves with hand) · Release (cube stops in bin, hand leaves). Gives pick order + cube→bin goals. |
| Depth | z is not observable monocularly → fixed **lift-height template**; x/y path shape + timing come from the human. Documented as a limitation. |

Output per clip — `data/extracted/clip_XXX.json`:
```json
{
  "clip_id": "clip_007", "layout_id": "L3", "fps": 30,
  "homography": [[...],[...],[...]], "table_size_cm": [60, 40], "cube_size_cm": 5,
  "initial_cubes": {"red": [12.1, 30.4], "green": [41.0, 8.2], "blue": [25.5, 19.9]},
  "bins": {"red": [55, 35], "green": [55, 20], "blue": [55, 5]},
  "picks": [
    {"order": 1, "cube": "green", "goal_bin": "green",
     "phases": {"approach": [0.9, 1.6], "grasp": [1.6, 1.9], "transfer": [1.9, 3.2], "release": [3.2, 3.5]},
     "ee_path_xy_cm": [[40.8, 8.5], [42.0, 10.3]]}
  ],
  "qa": {"occluded_frames": 14, "interpolated": true, "confidence": 0.91}
}
```
Also save an annotated debug video per clip (boxes, hand points, phase labels).

### Stage 3 — Retargeting (`retarget/`)
- `real2sim.py`: normalize table coords to [0,1], map to the robot's reachable workspace: `p_sim = R · (s * p_norm) + t` (stored in `configs/retarget.yaml`).
- `plan_to_waypoints.py`, per pick in human order: pre-grasp (10 cm above, hand down) → grasp (descend, close) → lift (template height) → transfer (human x/y path shape, resampled) → release (open, retreat).

### Stage 4 — Simulation (`sim/`)
- `scene.py`: the G1, a table, three cubes and three bins in Isaac Lab, laid out like each clip.
- `replay.py`: physics only. Does the robot really sort the cubes with this plan?
- `record.py`: the robot walks in and acts out the plan in front of its own camera. Saves pictures, joint positions, commands and the task text.
- Later sets also move the cubes a little and nudge the arms on the way, so one clip gives several demos.
- The recorder may use the simulator's knowledge, because it makes the training data; **the model never does.**
- Only runs with every cube in the right bin and no fall are kept. The result of every attempt is saved.
- **Control data (Policy C, round 1):** same recorder, but random layouts and random order, without any human video.

### Stage 5 — Dataset, QA, provenance (`dataset/`)
- `to_lerobot.py`: recordings → GR00T LeRobot format (parquet + mp4 + `meta/modality.json`), embodiment tag per the pinned release. Round 1 had two equal-size datasets, `human/` and `control/`; the G1 sets come from our videos only.
- `qa_checks.py` → [`data/qa_report.md`](data/qa_report.md): even timestamps · observation/action alignment · matching lengths and shapes · no missing numbers · no repeated demos · no test layout or test scene in the training data. Exit code 1 if anything is wrong; `tests/test_qa_checks.py` proves that damaged demos are noticed.
- `provenance.py` → [`data/provenance.csv`](data/provenance.csv): follows every filmed clip and random plan from video to training demo, with a fingerprint of each file and the reason for every rejection. It stops if a training demo is not exactly the recording it claims to be.

### Stage 6 — GR00T fine-tuning (`train/`, GPU pod)
- **GR00T N1.6** (3B), official recipe of the pinned release (`n1.6.1-release`). Vision and the lower 12 language layers stay frozen; the top 4 language layers, the state/action layers and the action model are trained (1.62 of 3.29 billion numbers). Round 1 used N1.5.
- On the G1 we train only **B**, from our videos. C (random plans) was trained in round 1 only, so round 2 makes no claim that videos beat random plans.
- NVIDIA's own G1 profile (`unitree_g1`) is used unchanged: head camera, 43 joint positions in; arms, hands, waist, hip height and walking command out, 30 moves ahead. The last two are constant in our demos.
- NVIDIA's model file has no joint ranges for this profile, so they come from our demos (`train/ranges.py`) and are the same for A and B. Brain A is NVIDIA's weights plus these ranges (`train/base_g1.py`).
- The N1.6 weights are licensed by NVIDIA for non-commercial use.
- Batch size, steps and seed are fixed in `configs/train*.yaml` before any test.
- `train.py human` → **B**, `train.py control` → **C** (round 1): identical settings, only the dataset differs.
- Keep loss curves + a base-vs-adapted weight-diff report (proves real adaptation).

---

## 7. Evaluation

- `eval/run_all.py` connects GR00T to Isaac Sim. GR00T gets the head camera, joint positions and the instruction only, and every run is saved as a video.
- **Policies:** **A** is NVIDIA's model without our training, **B** is trained on our videos, **C** is trained on random plans without any human video. All get the same scenes and seeds.
- **Test:** 30 scenes that were never used for training, then the same 30 with changed light, table and cube shades.
- **Measured per run:** correct cubes, full success, falls, drops, retries and time.
- Every try is kept, also the weak ones. Settings are chosen on separate practice scenes, never on the test scenes.

**What we learned**
- **Training on our videos changes what the robot does.** The untrained model sorts nothing and falls. The trained one mostly stays on its feet, picks up cubes and puts some of them into the right bins.
- **It is not reliable yet.** Sorting a whole scene is still rare. Precision is the gap: small errors add up while the robot moves, and it seldom tries again after a missed grab, because its demos show only clean runs.
- **The movements taken from our videos work well on this robot** when they are replayed without GR00T.
- **We do not claim that human videos beat random plans.** Policy C was trained in round 1 only, on the earlier GR1 robot, and it did better than B there. This comparison has not been repeated on the G1.

All measured results, with raw scores per scene, ranges and loss curves, are in [results/](results):
[G1 third try, with all tries side by side](results/g1_third_try_2026-12-29/README.md) · [second try](results/g1_second_try_2026-12-29/README.md) · [first try](results/g1_first_try_2026-12-28/README.md) · [round 1 with the ablation](results/round1_2026-12-13).

---

## 8. From GR00T N1.5 to N1.6

Round 1 used GR00T N1.5 on a Fourier GR1 that was fixed in place. For the final we moved to GR00T N1.6 and the Unitree G1.

| | Round 1 | Final |
|---|---|---|
| Model | GR00T N1.5 | GR00T N1.6 (3B, release `n1.6.1`) |
| Robot | Fourier GR1, fixed in place | Unitree G1, walks in and balances |
| Robot profile | NVIDIA's `gr1` | NVIDIA's `unitree_g1`, which the N1.5 release does not have |

**How it helped**
- **A ready-made G1 profile.** N1.6 knows the G1's body, so the camera, joints, arms, hands and waist connect without a profile of our own.
- **A more realistic robot.** With the G1 we could leave the fixed base and let the robot walk to the table and balance.
- **The rest of the pipeline stayed.** Filming, tracking and task plans are the same. Only the arm-movement step and the robot settings were redone, which shows that the method can move to a new robot.

The scores of the two rounds cannot be compared directly: model, robot and difficulty all changed at once. So we do not claim that N1.6 alone sorts better.

---

## 9. The robot in a warehouse

To show where this could be used, we built a dispatch station in Isaac Sim: a hall with racks, a marked walkway, a steel bench and one lane per color.
The cubes stand for parcels.

1. The G1 starts at the far end of the walkway and walks to the bench.
2. It picks up each parcel and puts it into the bin of its lane.
3. The same station also runs the four-cube task from [section 1](#1-what-we-built).

The robot, cubes, bins and physics are the same as in the training scene. The warehouse runs are **replays of movements planned from our videos**, in real physics.
The trained GR00T model has not been tested in the warehouse yet, and nothing has run on a real robot. The warehouse code and films are not in this repository yet.

**Possible uses:** sorting parcels and returns, sorting parts in a factory, waste and recycling lines.

---

## 10. Value, business model and scalability

- **The problem:** teaching a humanoid usually needs a person who drives the robot by hand, which is slow and expensive.
- **Our advantage:** a phone and printed markers are enough to record. Every movement is checked in physics, and every training demo can be traced back to its video.
- **For whom:** humanoid makers, robotics startups and labs, warehouse and factory automation teams.
- **Business model:** Skill-as-a-Service for companies: a price per trained skill, subscriptions for new skills and retraining, dataset licensing and integration work.
- **First customers:** pilots with a few robotics partners, then paid skills, then partnerships with robot makers.
- **Scalability:** one filmed clip becomes many recordings by moving the cubes in simulation, and many simulations run side by side in the cloud. A new task needs new clips and tracking. A new robot needs a new arm-movement step.
- **Before selling:** trials on a real robot, and a model with a commercial license (GR00T N1.6 is for non-commercial use only).

---

## 11. Rules we follow
1. **Valid conversion only:** human wrist motion is never relabeled as robot joint actions.
2. **Pinned stack:** exact Isaac Sim, Isaac Lab and GR00T versions in `configs/versions.yaml`.
3. **No privileged state for the model:** GR00T sees the camera, its own joints and the instruction. The two balance helpers use the body's exact position from the simulator, never cube positions (see [section 2](#2-quick-start-laptop)).
4. **Data hygiene:** even timestamps, aligned observations and actions, no missing values, no test scene in the training data, rejected movements listed with reasons.
5. **Repo hygiene:** no keys or tokens. Videos, datasets and model files stay out of git.

---

## 12. Team

**Team HoneyPot**

| Member | Owns |
|---|---|
| Ahmed Umar (lead) | Robot motion: arm movements, grip, physics |
| Swapnil Biswas | AI training: data, GR00T, GPU runs |
| Faiz Mohammed Saleem | Vision and data: filming, tracking, phases |
| Shifa Ali | Simulation: Isaac Sim, recordings, tests |

---

## 13. GPU pod (RunPod) setup
- **GPU:** A40 / A6000 (48 GB) for GR00T training; `pod/check.sh` prints the memory N1.6 really uses. For N1.5, NVIDIA says an RTX 4090 (24 GB) runs out of memory unless the main action model is left untrained. A 4090 is fine for Isaac Sim.
- **Steps and scripts:** [pod/README.md](pod/README.md). Image: a RunPod PyTorch one with Ubuntu 22.04 or 24.04; `pod/setup.sh` installs the rest.
- **Storage:** only `/workspace` (network volume, ~100 GB) survives a stop. Container disk ~50 GB.
  Put code, venv, `HF_HOME=/workspace/hf_cache`, Isaac Sim caches, datasets, checkpoints, logs, videos in `/workspace`.
- **Backups:** code → this repo · recordings, datasets and models → copied to a laptop, checksums compared.
- Test a new pod in the first 10 min: `nvidia-smi`, driver version vs Isaac Sim requirements, one headless sample. `pod/film/` shows the live Isaac Sim window in a browser.

---

## 14. Risks and next steps

| Risk | What we do about it |
|---|---|
| The model is not reliable yet | Record missed grabs and how to recover from them, train again, test again |
| Human videos may not beat random plans | Train both on the G1 with the same amount of data and report the result either way |
| It works in simulation but not on a real robot | Vary light, colors and physics; estimate the body's position from sensors; trial on a real G1 |
| Vision fails on a clip | Reject it, log the reason, film again |
| GPU unavailable | Another RTX card with enough memory; the setup scripts make switching easy |
