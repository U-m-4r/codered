# Human Video → Humanoid Skill Adaptation

**Code Red 2026 · Track 4 · Problem Statement 2 · Sponsor: XP Robotics**
Stack: NVIDIA Isaac Sim · Isaac Lab · GR00T N1.6 (round 1: N1.5)

We film humans sorting colored cubes into bins, extract the task structure from those videos with computer vision,
turn it into physically valid robot trajectories in Isaac Sim, fine-tune NVIDIA's pretrained GR00T humanoid policy
on that data, and **prove** that the human videos are what made the robot better.

> 📄 Full documents: [Problem statement explained](docs/Track4_PS2_Explained.pdf) · [MVP implementation plan](docs/Track4_PS2_MVP_Implementation_Plan.pdf)

---

## Contents
1. [Status](#1-status)
2. [Quick start (laptop)](#2-quick-start-laptop)
3. [What runs where](#3-what-runs-where)
4. [Pipeline overview](#4-pipeline-overview)
5. [Repository layout](#5-repository-layout)
6. [Stage-by-stage implementation](#6-stage-by-stage-implementation)
7. [Evaluation and proof](#7-evaluation-and-proof)
8. [Rules we must follow](#8-rules-we-must-follow)
9. [Scoring](#9-scoring)
10. [Team split and timeline](#10-team-split-and-timeline)
11. [GPU pod (RunPod) setup](#11-gpu-pod-runpod-setup)
12. [Risks and fallbacks](#12-risks-and-fallbacks)
13. [Open questions for organizers](#13-open-questions-for-organizers)

---

## 1. Status

| Milestone | Date | State |
|---|---|---|
| Problem statement analysed, MVP plan written | Dec 10 | ✅ done (`docs/`) |
| Repo skeleton + laptop environment | Dec 10 | ✅ done |
| Demo recording: 54 clips, 12 layouts (2 clips rejected, see `data/extracted/rejections.csv`) | Dec 12 | ✅ done |
| Vision pipeline → 52 plan files (48 train, 4 test) | Dec 12 | ✅ done |
| Retargeting → waypoints: 46 of 48 human plans, 99 of 100 random control plans accepted | Dec 13 | ✅ done |
| Isaac Sim physics check: all 3 cubes sorted in 44/46 human and 97/99 control replays | Dec 13 | ✅ done |
| Camera recording in Isaac Sim: 44/46 human and 49/50 control demos sorted all 3 cubes | Dec 13 | ✅ done (on the laptop) |
| GR00T datasets: 44 human + 44 control demos, about 20 min each | Dec 13 | ✅ done (GR00T N1.5 loads both) |
| Training scripts ([train/](train/README.md)), tried on the laptop with a cut-down GR00T | Dec 13 | ✅ done |
| Test scripts ([eval/](eval/README.md)): 30 unseen scenes, known-good movements score 30/30 | Dec 13 | ✅ done |
| Pod scripts ([pod/](pod/README.md)): setup, trial, full run, copy back | Dec 13 | ✅ done (used for the first full run) |
| GR00T fine-tune: B and C, 5,000 steps each, 1.3 h each on an A40 | Dec 13 | ✅ done ([training report](results/round1_2026-12-13/training_report.json)) |
| First evaluation of A, B and C: 180 test runs | Dec 13 | ✅ done ([results](results/round1_2026-12-13/report.md)) |
| **Round 2:** 60 new clips, one per layout (L01 to L48 train, L49 to L60 test only) | Dec 28 | ✅ done, all 60 tracked |
| Robot changed from the fixed GR1 to a **Unitree G1 that walks to the table and balances while it sorts** | Dec 28 | ✅ done |
| Physics check on the G1, walking in first: 43/48 video layouts fully sorted, 136/144 cubes, no falls | Dec 28 | ✅ done |
| Camera recording, dataset (41 demos), 30 new test scenes (12 from our test clips, 18 random) for the G1 | Dec 28 | ✅ done |
| First try on the G1: B trained 5,000 steps, A and B tested on the rented GPU | Dec 28 | ✅ done: B 2/90 cubes, no full sort ([results](results/g1_first_try_2026-12-28/README.md)) |
| Second try: 418 demos from the same 48 training clips, cubes moved up to about 2.5 cm, 10,000 steps | Dec 29 | ✅ done: B 13/90 cubes, no full sort ([results](results/g1_second_try_2026-12-29/README.md)) |
| Third try: 758 demos, some with cubes moved further, 5,000 more steps | Dec 29 | ✅ done: B 10/90 cubes, 1/30 full sorts, level with the second try ([results](results/g1_third_try_2026-12-29/README.md)) |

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
- Table coordinates are left-handed; `retarget/real2sim.py` converts them..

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
- Each recording run took about 9 minutes on an RTX 4050 laptop (6 GB) with other apps closed. Finished demos are skipped if you restart.
- Only demos with all 3 cubes in the right bins are kept. Per-demo physics results: `data/waypoints/sim_check_*.json`.
- Every demo has its own layout (round 1: 10 layouts for B).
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
GR00T fine-tune:  Policy B (human-derived)  vs  Policy C (matched control)
   │  train/
   ▼
Closed-loop evaluation of A (base) / B / C on identical held-out seeds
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
- Vary layouts; log `clip_id, layout_id, pick order, notes`. **Hold out 2 layouts for testing only.**
- MVP: 10–15 clips over ~5 layouts. Full: 30–60 clips over 10+ layouts.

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

### Stage 4 — Simulation (`sim/`, GPU pod)
- Use the **organizer-supplied environment** if provided; otherwise start from Isaac Lab's humanoid tabletop pick-place example (e.g. GR1T2) + 3 cubes + 3 bins/zones. Check NVIDIA's IsaacLabEvalTasks-style GR00T reference for reusable plumbing.
- `generate_episodes.py`: reset scene **to each clip's layout** → small randomization (±1–2 cm, lighting, textures) → IK (differential / Pink IK) + scripted hand → record head-camera RGB, joint state, actions sent, task text, `clip_id / episode_id / seed`.
- Generator may use privileged sim state (it's supervision generation); **the policy never does.**
- `validate.py`: accept only if all 3 cubes in correct bins, no fall, no cube off workspace, joint limits OK, finite values. Rejections → `rejections.csv` with reason (`IK_unreachable`, `grasp_slip`, `cube_dropped`, `robot_fell`, `timeout`).
- **Control dataset (Policy C):** same generator, same episode count and randomization, but random layouts, random pick order, straight-line paths — no human information.

### Stage 5 — Dataset, QA, provenance (`dataset/`)
- `to_lerobot.py`: HDF5 → GR00T LeRobot format (parquet + mp4 + `meta/modality.json`), embodiment tag per the pinned release. Two equal-size datasets: `human/`, `control/`.
- `qa_checks.py` → [`data/qa_report.md`](data/qa_report.md): even timestamps · observation/action alignment · matching lengths and shapes · no missing numbers · no repeated demos · no test layout or test scene in the training data. Exit code 1 if anything is wrong; `tests/test_qa_checks.py` proves that damaged demos are noticed.
- `provenance.py` → [`data/provenance.csv`](data/provenance.csv): follows every filmed clip and random plan from video to training demo, with a fingerprint of each file and the reason for every rejection. It stops if a training demo is not exactly the recording it claims to be.

### Stage 6 — GR00T fine-tuning (`train/`, GPU pod)
- **GR00T N1.6** (3B), official recipe of the pinned release (`n1.6.1-release`). Vision and the lower 12 language layers stay frozen; the top 4 language layers, the state/action layers and the action model are trained (1.62 of 3.29 billion numbers). Round 1 used N1.5.
- On the G1 we train only **B**, from our videos. C (random plans) was trained in round 1 only, so round 2 makes no claim that videos beat random plans.
- NVIDIA's own G1 profile (`unitree_g1`) is used unchanged: head camera, 43 joint positions in; arms, hands, waist, hip height and walking command out, 30 moves ahead. The last two are constant in our demos.
- NVIDIA's model file has no joint ranges for this profile, so they come from our demos (`train/ranges.py`) and are the same for A and B. Brain A is NVIDIA's weights plus these ranges (`train/base_g1.py`).
- The N1.6 weights are licensed by NVIDIA for non-commercial use.
- Batch 32, 5,000 steps, checkpoint every 1,000, fixed seed (`configs/train.yaml`).
- `train.py human` → **B**, `train.py control` → **C**: identical settings, only the dataset differs.
- Keep loss curves + a base-vs-adapted weight-diff report (proves real adaptation).
- End scripts with `runpodctl stop pod $RUNPOD_POD_ID`.

---

## 7. Evaluation and proof

- `eval/run_all.py`: GR00T inference server ↔ Isaac Sim client. Inputs: head-camera RGB + proprioception + instruction only. Execute action chunks; record every rollout to mp4.
- Policies: **A** base · **B** human-adapted · **C** matched control — **same seeds** for all.
- 30 held-out scenes per policy, then the same 30 with changed light, table and cube shades.
- Round 2: the G1 can fall, and falls are counted. In round 1 the base was fixed.
- Metrics per episode: correct cubes (0–3) · full success · fell · drops · retries · completion time.

### Round 1 results (Dec 13, GR00T N1.5)

30 unseen scenes, 90 cubes, same scenes and seeds for all three:

| Policy | Full sorts | Correct cubes | Cubes lifted | Drops | Wrong bin | Mean time of full sorts |
|---|---|---|---|---|---|---|
| A — base, untrained on this task | 0/30 | 0/90 | 0/90 | 0 | 0 | - |
| B — trained on our videos | 5/30 | 32/90 | 59/90 | 10 | 5 | 36.4 s |
| C — trained on random plans | 11/30 | 48/90 | 72/90 | 7 | 9 | 34.1 s |

Same 30 scenes with changed light, table and cube shades:

| Policy | Full sorts | Correct cubes | Cubes lifted | Drops | Wrong bin | Mean time of full sorts |
|---|---|---|---|---|---|---|
| A — base, untrained on this task | 0/30 | 0/90 | 4/90 | 4 | 0 | - |
| B — trained on our videos | 1/30 | 28/90 | 53/90 | 10 | 8 | 24.1 s |
| C — trained on random plans | 12/30 | 55/90 | 79/90 | 8 | 9 | 37.4 s |

**Corrected on Dec 28.** The tables above missed five cubes that lay tilted in the right bin, because the height limit was a little too low. We changed the rule after seeing the scores, so here are both counts, for every brain ([details](results/round1_2026-12-13/rescored.md)):

| Policy | Full sorts, old → new | Correct cubes, old → new | Changed looks: full sorts | Changed looks: cubes |
|---|---|---|---|---|
| A — base | 0 → 0 of 30 | 0 → 0 of 90 | 0 → 0 | 0 → 0 |
| B — our videos | 5 → **6** of 30 | 32 → **35** of 90 | 1 → **2** | 28 → **29** |
| C — random plans | 11 → **12** of 30 | 48 → **49** of 90 | 12 → 12 | 55 → 55 |

What it means (corrected count):
- **Training works.** B places 38.9 points more cubes than A (95 % range +25.6 to +52.2).
- **We cannot yet say our videos beat random plans.** C did better than B: 15.6 points more cubes in the normal scenes (range -2.2 to +33.3, so this could be chance) and 28.9 more with changed looks (+11.1 to +46.7, a clear gap).
- **Where B loses cubes:** it lifts 59 of 90 but gets only 35 into the right bin, so carrying and releasing is its biggest gap ([failure analysis](results/round1_2026-12-13/failures.md)).
- **A possible reason, not proven:** both have 44 demos, but B's cover only 10 layouts and C's cover 44.
- Falls are left out: the base is fixed, so the robot cannot fall.

![How far each cube got](results/round1_2026-12-13/failures_steps.png)

Full report, raw scores per scene and loss curves: [results/round1_2026-12-13](results/round1_2026-12-13/).

### Round 2 results on the Unitree G1 (Dec 28, GR00T N1.6)

Harder than round 1: the robot walks to the table, stands freely and can fall. 30 unseen scenes, 90 cubes, same scenes and seeds for A and B:

| Policy | Full sorts | Correct cubes | Cubes lifted | Falls | Changed looks: cubes |
|---|---|---|---|---|---|
| A — base, untrained on this task | 0/30 | 0/90 | 15/90 | 30 | 0/90 |
| B — trained on our videos, first try (41 demos) | 0/30 | 2/90 | 11/90 | 5 | 0/90 |
| B — second try (418 demos) | 0/30 | **13/90** | 23/90 | 4 | 11/90, one full sort |
| B — third try (758 demos) | 1/30 | 10/90 | 31/90 | 4 | **14/90** |

- **Training on our videos helps.** B's second try places 14.4 points more cubes than A (95 % range +6.7 to +22.2) and 12.2 more than its first try (+3.3 to +21.1).
- **B does not sort reliably on the G1 yet.** The best try fully sorted 1 of 30 scenes, and the third try is level with the second (24 of 180 cubes each over both tests).
- **The movements taken from our videos do work on this robot:** replayed without GR00T, they sort 43 of 48 training layouts and 136 of 144 cubes, with no falls. This is a replay, not the trained brain.
- **The gap is precision.** On 24 layouts it was trained on, B's second try gets 20 of 72 cubes. Small errors add up while it moves, and its demos show no second attempts.
- C was not trained on the G1, so round 2 says nothing about videos against random plans.
- All tries are tested on the same 30 scenes, and every try is reported. Settings are chosen on separate practice scenes.

Report **percentage-point** changes for B−A and B−C, plus limitations (z template, monocular camera, small data, sim only).

---

## 8. Rules we must follow
1. **Valid conversion only** — no relabeling human wrist motion as robot joint actions.
2. **Pinned stack** — exact Isaac Sim / Isaac Lab / GR00T revisions + organizer locomotion controller, recorded in `configs/versions.yaml`.
3. **No privileged state** — evaluated policy sees approved cameras + proprioception only; sim state is for scoring.
4. **Data hygiene** — monotonic timestamps, aligned obs/actions, consistent dims, finite values, no train/test scene overlap, rejected trajectories reported with reasons.
5. **Repo hygiene** — repo is public: never commit API keys / HF / RunPod tokens. Videos, datasets, checkpoints stay out of git.

---

## 9. Scoring

| Criterion | Points |
|---|---|
| Human video pipeline (traceable extraction 10, valid supervision 10, data QA 5) | 25 |
| Post-training evidence (actual adaptation 10, fair comparison + ablation 10) | 20 |
| Autonomous sorting (30 × full-success fraction over 30 episodes) | 30 |
| Robustness (10 × success in changed-appearance scenes, 5 × non-fall fraction) | 15 |
| Reproducibility + explanation (runnable artifacts 5, analysis + limitations 5) | 10 |

~55 points don't depend on success rate → traceability, fair ablation and honest reporting matter as much as the demo.

---

## 10. Team split and timeline

| Role | Owns |
|---|---|
| **A — Vision** | recording, calibration, detection, hands, phases, clip JSONs, debug videos |
| **B — Sim / Retarget** | scene, real2sim, waypoints, IK, episode generation, validation |
| **C — Training** | pod + setup, GR00T install, LeRobot conversion, fine-tunes B and C |
| **D — Eval / Docs** | QA, provenance, rollout/metrics/report scripts, README |

**Day 1 (Dec 10, laptops, $0):** record clips; vision → JSONs; retarget code tested on JSONs; QA/provenance/metrics on fake data; late: rent pod, install Isaac Sim / Isaac Lab / GR00T in `/workspace`.
**Day 2 (Dec 11, pod ~6–10 h):** generate + validate episodes → convert + QA → fine-tune B, C → evaluate A/B/C on 10 seeds → report → back up → stop pod.
**Dec 12–27 (laptops):** record full 30–60 demos, polish scripts.
**Dec 28 (hackathon):** scale data, 5k–10k steps, full evaluation + ablation, final report.

---

## 11. GPU pod (RunPod) setup
- **GPU:** A40 / A6000 (48 GB) for GR00T training; `pod/check.sh` prints the memory N1.6 really uses. For N1.5, NVIDIA says an RTX 4090 (24 GB) runs out of memory unless the main action model is left untrained. A 4090 is fine for Isaac Sim.
- **Steps and scripts:** [pod/README.md](pod/README.md). Image: a RunPod PyTorch one with Ubuntu 22.04 or 24.04; `pod/setup.sh` installs the rest.
- **Storage:** only `/workspace` (network volume, ~100 GB) survives a stop. Container disk ~50 GB.
  Put code, venv, `HF_HOME=/workspace/hf_cache`, Isaac Sim caches, datasets, checkpoints, logs, videos in `/workspace`.
- **Backups:** code → this repo · checkpoints/datasets → private Hugging Face repo · videos → Google Drive.
- **Budget:** MVP ~$4–9 · idle volume Dec 12–27 ~$4 · hackathon ~$8–18 → **~$15–30 total**.
- Test a new pod in the first 10 min: `nvidia-smi`, driver version vs Isaac Sim requirements, one headless sample. Record videos to files; don't rely on livestreaming.

----

## 12. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Humanoid grasp keeps failing | Receiving zones instead of bins (allowed); bigger cubes / more friction; log failures |
| GR00T OOM on 24 GB | Batch 8 → 4, frozen backbone; switch to A40 |
| Policy B ≈ 0 % success | Report honestly: loss curves, weight diffs, per-cube metrics; scale on Dec 28 |
| Isaac Sim install eats hours | Official container image as pod image / pinned template |
| Vision fails on some clips | Reject, log reason, re-record |
| GPU unavailable | Another RTX card (4090 / A6000 / A40); volume + backups make switching easy |

------

## 13. Open questions for organizers
1. Which humanoid and Isaac Lab environment is supplied? Is the sorting scene provided?
2. ~~Exact GR00T checkpoint and revision~~: we use N1.6, exact version in `configs/versions.yaml`.
3. Is compute provided on Dec 28?
4. What exactly counts as the "matched training run without human-derived supervision"?
5. Are the 30 held-out episodes and changed-appearance scenes provided?
6. Which cameras are "approved" for the policy?
7. Does the base checkpoint already do this task at all?
