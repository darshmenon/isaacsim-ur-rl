# isaacsim-ur-rl

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-4.x-76b900?logo=nvidia)](https://developer.nvidia.com/isaac-sim)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)

Reinforcement learning for UR arm reach and pick-and-place tasks in **NVIDIA Isaac Sim**, using **SAC** (Stable Baselines 3) with a custom gym environment backed by the Isaac Sim physics engine.

![Isaac Sim 4.5 motion simulation](docs/isaac_sim_premiere.png)

![UR10 reach task training in Isaac Sim](docs/isaac_sim_screenshot.png)

**Contents**
- [What it does](#what-it-does)
- [Status (read this first)](#status-read-this-first)
- [Scripted demo: UR10 colour pick (Isaac Sim 4.5)](#scripted-demo-ur10-colour-pick-isaac-sim-45)
- [Impedance & motor analysis](#impedance--motor-analysis)
- [Structure](#structure)
- [Requirements](#requirements)
- [Train](#train)
- [Run a Trained Policy](#run-a-trained-policy)
- [Config](#config)
- [Force-Aware VLA Extension](#force-aware-vla-extension)
- [Author](#author)

## What it does

- Trains a SAC policy to control a UR10 arm to reach randomized 3-D targets in Isaac Sim
- Multi-arm variant (`ur_reach_multi_env.py`) for parallel training across several robot instances
- Saves checkpoints every 50k steps; best model saved automatically via `EvalCallback`
- Runs trained policies with or without a window

---

## Status (read this first)

- The SAC reach code in this repo (`ur_reach_env.py`, `ur_reach_multi_env.py`, `train.py`) is here to run, but **no trained model and no results table are committed**. `models/best_model.zip`, used in the commands below, does not exist until you train one. I did not re-run the SAC training for this update, so no success rate is claimed.
- The impedance, motor and VLA sections below are analysis scripts with their own plots in `docs/`; check each script's output before relying on a number.
- The colour pick clip further down is a **separate scripted demo** (Isaac's `PickPlaceController`), not a learned policy.

---

## Scripted demo: UR10 colour pick (Isaac Sim 4.5)

The UR10 picks four coloured cubes one after another with Isaac's `PickPlaceController` and a suction gripper (`ur10_pick_by_color.py`). In this one run, with fixed cube positions, all four ended in their own slot with 0.000 m error. No learning is involved. `end_effector_offset` must be small (0.025 m), or the cup never grips. The clip shows the whole workspace and plays at 6x speed; the slots are empty floor, so you only see them once a cube lands.

![UR10 colour pick](docs/ur10_pick_by_color.gif)

### Trained: UR10 reach (Isaac Lab stock task)

`Isaac-Reach-UR10-v0`, rsl_rl PPO, 1024 environments, 200 iterations, one seed. The policy moves the end effector toward a sampled target pose. A short evaluation (256 environments, 1500 steps, one seed; the `Play` version of the task) gives an end-effector position error of **4.2 cm** and orientation error of 0.17 rad, with every environment running to the time limit. This is not a success rate, and there is no baseline to compare with. The evaluation script is `scripts/eval_policy.py` in [isaac-sim-robots](https://github.com/darshmenon/isaac-sim-robots).

![UR10 reach](docs/ur10_reach.gif)

More Isaac demos, with honest numbers, are in [isaac-sim-robots](https://github.com/darshmenon/isaac-sim-robots). The ROS 2 side of the arm is [UR3_ROS2_PICK_AND_PLACE](https://github.com/darshmenon/UR3_ROS2_PICK_AND_PLACE).

---

## Impedance & motor analysis

Effort-mode joint impedance on the UR10, with stiff/soft gain comparison and a fuller tracking / torque / compliance / IK pack. Cross-checked with **Drake** inverse dynamics on the same UR10 URDF.

![UR10 impedance motor analysis — stiff vs soft](docs/impedance_motor_analysis.png)

*Stiff vs soft impedance: tracking error, motor torque, and mechanical power (`analyze_impedance_motors.py`).*

![UR10 impedance full-pack analysis](docs/impedance_full_pack_analysis.png)

*Isaac full pack with gravity enabled and τ clipped to UR max efforts (`analyze_impedance_full_pack.py`).*

![Drake UR10 dynamics reference](docs/drake_dynamics_analysis.png)

*Drake reference: gravity, inverse-dynamics torque envelope vs datasheet limits, IK (`analyze_dynamics_drake.py`).*

```bash
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -u analyze_impedance_motors.py --headless
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -u analyze_impedance_full_pack.py --headless
.venv/bin/python -u analyze_dynamics_drake.py   # no Isaac / GPU needed
.venv/bin/python -u analyze_openarm_motors.py   # OpenArm Damiao motor kits (MuJoCo)
```

### OpenArm — different motors (custom)

[Enactic OpenArm](https://github.com/enactic/openarm) uses modular **Damiao** BLDC actuators (±7–40 N·m) instead of UR industrial servos. Clones live under `~/openarm_mujoco` and `~/openarm_description`. MuJoCo compares Damiao / flat-10 / weak / strong torque packs:

![OpenArm motor kit comparison](docs/openarm_motor_comparison.png)

*Custom motor kits on OpenArm v1 — peak τ vs limit, saturation, tracking (`analyze_openarm_motors.py`). Full write-up: `docs/openarm_motor_comparison.md`.*

Isaac PhysX check (same kits, URDF import):

![OpenArm Isaac motor kit comparison](docs/openarm_isaac_motor_comparison.png)

*Isaac Sim effort-mode left-arm kits (`analyze_openarm_isaac.py`) — see `docs/openarm_isaac_motor_comparison.md`.*

Live view (`view_openarm_live.py`):

![OpenArm live MuJoCo view](docs/openarm_live_mujoco.png)

*MuJoCo OpenArm during Damiao v2 live run.*

![OpenArm live motor graphs](docs/openarm_live_graphs.png)

*Live graphs — tracking, |τ| vs limits, error, rolling saturation. Fixed a stale zero-order-hold torque bug (control was computed once per 50 Hz tick and held across physics substeps) plus a unit-mass damping assumption that ignored the wrist links' tiny inertia — both caused chronic 100% saturation and runaway tracking error on J1/J3/J5–J7. Now: RMS≈0.015 rad, 0% saturation.*

![OpenArm live motor graphs, screen recording](docs/openarm_live_demo.gif)

*Same live viewer in motion (screen recording, ~3.6× sped up) — clean tracking holding at 0% saturation.*

```bash
.venv/bin/python -u analyze_openarm_motors.py
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -u analyze_openarm_isaac.py --headless
.venv/bin/python -u view_openarm_live.py
.venv/bin/python -u view_openarm_live.py --spring soft --kit damiao_v2
.venv/bin/python -u view_openarm_live.py --config configs/openarm_motor.yaml
# live keys: [/]=spring  -/==damping  1-4=presets  Tab=kit
```

---

## Structure

```
isaacsim-ur-rl/
├── train.py              # SAC training entry point
├── run_policy.py         # Load and visualize a trained policy
├── envs/
│   ├── ur_reach_env.py       # Single UR10 gym environment
│   └── ur_reach_multi_env.py # Multi-robot variant
├── configs/
│   └── sac_reach.yaml    # Hyperparameters and env config
├── models/               # Saved policy checkpoints (gitignored)
└── logs/                 # TensorBoard training logs
```

---

## Requirements

- NVIDIA Isaac Sim 4.x (via Omniverse launcher or pip install)
- Python 3.10+
- CUDA-capable GPU

```bash
pip install -r requirements.txt
```

---

## Train

```bash
# Without a window (faster)
python train.py --headless --timesteps 1000000

# With GUI
python train.py --timesteps 500000

# Custom config
python train.py --headless --config configs/sac_reach.yaml
```

Checkpoints saved to `models/`. Best model: `models/best_model.zip`.

---

## Run a Trained Policy

```bash
python run_policy.py --model models/best_model.zip --episodes 10

# Without a window
python run_policy.py --model models/best_model.zip --headless
```

---

## Config

Edit `configs/sac_reach.yaml` to tune hyperparameters:

```yaml
policy: MlpPolicy
learning_rate: 0.0003
buffer_size: 300000
batch_size: 256
gamma: 0.99
tau: 0.005
ent_coef: auto
train_freq: 1
gradient_steps: 1
learning_starts: 5000
eval_freq: 20000
n_eval_episodes: 10

env:
  action_scale: 0.3
  target_radius: 0.05
  reach_bonus: 10.0
  max_episode_steps: 500
```

---

## Force-Aware VLA Extension

Adds contact-force sensing and a fine-tuning pipeline on top of the reach task, toward fine-tuning an existing VLA/manipulation policy (LeRobot's ACT, then SmolVLA) rather than designing a new architecture from scratch.

![Wrist-camera footage from a collected demonstration episode](docs/wrist_camera_preview.gif)

*Wrist-camera view from `collect_data.py`, 224×224 @ recorded fps — scene lighting is a known rough edge, not a rendering bug.*

- **`envs/ur_force_env.py`** — `URForceReachEnv`, a 21-dim-observation variant of `URReachEnv` adding wrist contact force (via `RigidContactView`, force-only in v1) and two `control_mode`s: `"position"` (drive-based, with optional virtual-compliance `impedance_gain`) and `"impedance"` (true torque control: `switch_control_mode("effort")` + a manually computed `tau = Kp*(q_des-q) + Kd*(0-qdot)`, gains in `configs/env_force_reach.yaml`). Both modes command through `apply_action(...)` rather than `set_joint_positions()` (which teleports rather than physically drives — see `robocloud.md` for details), so contact/impedance behavior is physically grounded.
- **`collect_data.py`** — rolls out episodes using a scripted reach-to-target controller (proportional base-yaw + bang-bang shoulder/elbow, tracking `dist`-to-target; not Isaac Sim's `RMPFlowController`, whose preset config was found to mismatch this gripper-less robot — see `robocloud.md`) and dumps raw `.npz` episodes to disk (state + wrist RGB + action + task instruction). Runs under this repo's own `.venv` (Python 3.10).
- **`package_dataset.py`** — reads those raw `.npz` files and builds a real `LeRobotDataset`. Runs under `.venv312` (Python 3.12, see below) — **not** the Isaac Sim `.venv`.
- **`train_act.py`** — thin wrapper around LeRobot's `lerobot-train` CLI to fine-tune ACT on the packaged dataset. No LeRobot core changes needed — force channels ride along as extra `observation.state` dims. Runs under `.venv312`.
- **`run_policy_act.py`** — closed-loop evaluation of the fine-tuned ACT policy in Isaac Sim (mirrors `run_policy.py`'s structure).
- **`configs/env_force_reach.yaml`, `configs/act_train.yaml`, `configs/smolvla_train.yaml`** — env/training configs; SmolVLA is a documented phase-2 stretch goal, not wired to a training script yet.

**Two Python versions are required** — Isaac Sim is fixed at 3.10, but `lerobot` requires >=3.12 and pins an older torch, so it can't be installed into the Isaac Sim `.venv`. One-time setup for a second venv:

```bash
virtualenv -p python3.12 .venv312   # stdlib `venv` needs python3.12-venv (ensurepip),
                                     # which may be missing; virtualenv sidesteps that
.venv312/bin/pip install -e "../lerobot[dataset]"
```

```bash
# 1. Record raw episodes (Isaac Sim .venv, py3.10)
.venv/bin/python collect_data.py --headless --config configs/env_force_reach.yaml

# 2. Package into a LeRobotDataset (.venv312, py3.12)
.venv312/bin/python package_dataset.py --config configs/env_force_reach.yaml

# 3. Fine-tune ACT (.venv312, py3.12)
.venv312/bin/python train_act.py --config configs/act_train.yaml

# 4. Evaluate closed-loop (Isaac Sim .venv, py3.10 -- see Status below)
.venv/bin/python run_policy_act.py --checkpoint outputs/act_v0/checkpoints/last --headless
```

**Viewing collected data**: `package_dataset.py` writes the wrist-camera footage as a standard mp4, playable in any video player:
`datasets/<output_root>/videos/observation.images.wrist/chunk-000/file-000.mp4` (all episodes concatenated back-to-back, 224×224 @ the configured fps).

Status: steps 1–3 verified working end-to-end on a real 20-episode run — data collected, packaged (14,820 frames), and a 3000-step ACT training run's loss dropped from ~12.5 to ~0.8. Step 4 has an unresolved architecture problem: `run_policy_act.py` needs to load an `ACTPolicy` (lerobot, py3.12) *inside* the Isaac Sim loop (py3.10) — the same version conflict, but this time there's no simple "write to disk and read separately" split since it's live inference. Needs its own design (e.g. IPC to a persistent `.venv312` subprocess, or reimplementing ACT inference with only `torch`) before milestone 4.

### π₀ (OpenPI) fine-tune — alternate VLA backbone

`train_pi0.py` fine-tunes [OpenPI](https://github.com/Physical-Intelligence/openpi) π₀ / π₀.₅ on the same packaged reach-contact dataset, as an alternative to the ACT path above. Runs against a separate OpenPI checkout at `~/openpi` (its own `.venv` — not Isaac Sim's `.venv` or `.venv312`), using LoRA by default (`pi0_ur10_reach_lora`, ~22GB+ VRAM) with a full-finetune config (`pi0_ur10_reach`, ~70GB) also available.

```bash
# uses the packaged LeRobotDataset from step 2 above
python train_pi0.py --config configs/pi0_train.yaml
python train_pi0.py --dry-run   # print commands without running
```

Status: scaffold only — not yet run end-to-end. `config_name` in `configs/pi0_train.yaml` must match a `TrainConfig.name` registered in OpenPI's `training/config.py`.

---

## Author

**darshmenon** — [github.com/darshmenon](https://github.com/darshmenon)
