# Franka Arm World Model

Visual MPC and World Model control for 2D tabletop block pushing with a **Franka Emika Panda** arm in MuJoCo.

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full project roadmap (position-based MLP + CEM first, then DINO-WM + Visual MPC with human perturbations).

## Repository Structure

```text
Franka-Arm-World-Model/
├── assets/
│   ├── franka_emika_panda/    # Franka Panda model (MuJoCo Menagerie)
│   └── franka_table.xml       # Tabletop scene, cameras, and red block
├── sim/                       # Reusable simulation library
│   ├── config.py              # Shared paths and workspace/action conventions
│   ├── robot.py               # Model loader (with gravcomp), IK, smooth control
│   ├── policy.py              # Mixed pushing policy and single-episode runner
│   └── utils.py               # Lightweight PNG writer
├── models/                    # World model architectures
│   ├── mlp_wm.py              # Position-based residual MLP world model
│   └── dino_encoder.py        # Frozen DINOv2 ViT-S/14 visual encoder & crop preprocessing
├── planning/                  # Trajectory optimizers (CEM + MPC)
│   └── cem.py                 # Model-agnostic vectorized CEM planner
├── scripts/                   # Runnable CLI scripts
│   ├── demos/                 # Interactive viewer, demos, and camera renders
│   │   ├── view_scene.py
│   │   ├── move_demo.py
│   │   ├── explore.py
│   │   ├── run_mpc.py         # Live closed-loop MPC demo with goal marker & mouse perturbation
│   │   ├── render_cameras.py
│   │   └── generate_renders.py
│   ├── data/                  # Dataset collection and validation
│   │   ├── collect_positions.py
│   │   └── check_dataset.py
│   ├── train/                 # Model training
│   │   └── train_mlp.py
│   └── eval/                  # Model and planner evaluation
│       ├── eval_mlp.py
│       ├── eval_cem.py
│       └── encoder_test.py
├── docs/                      # Roadmap and diagrams
├── data/                      # (gitignored) Collected datasets
├── checkpoints/               # (gitignored) Trained model weights
├── renders/                   # (gitignored) Camera renders, loss curves, rollouts
├── requirements.txt
└── README.md
```

## Setup

Using `uv` (recommended):

```bash
uv venv --python 3.12
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install PyTorch with CUDA first if you have an NVIDIA GPU:
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
```

## Quick Start

```bash
# 1. Inspect the 3D scene and demos
python scripts/demos/view_scene.py
python scripts/demos/move_demo.py
python scripts/demos/explore.py --seed 0

# 2. Render camera views into renders/cameras/ and renders/overhead/
python scripts/demos/render_cameras.py
python scripts/demos/generate_renders.py

# 3. Collect and validate the position dataset
python scripts/data/collect_positions.py --episodes 1000
python scripts/data/check_dataset.py

# 4. Train and evaluate the position-based MLP world model
python scripts/train/train_mlp.py
python scripts/eval/eval_mlp.py

# 5. Run live closed-loop CEM + MPC demo (drag the red block with Ctrl + right-drag!)
python scripts/demos/run_mpc.py
python scripts/eval/eval_cem.py

# 6. Run the DINOv2 encoder test
python scripts/eval/encoder_test.py
```

## Shared Simulation Conventions (`sim/config.py`)

- **World frame:** robot base at `(0, 0, 0)`, tabletop at `z = 0`, `x` forward, units in meters.
- **Workspace:** `x ∈ [0.35, 0.75] m`, `y ∈ [-0.22, 0.22] m`.
- **Gripper:** closed, pointing down, tip height `z = 0.025 m` (gravity compensation enabled).
- **Action:** 2D Cartesian delta `(dx, dy)` clipped to `±0.025 m`, executed over `0.3 s` (`0.15 s` ramp + `0.15 s` hold).
- **Cameras:** `overhead` (dataset camera, `640×480`) and `front` (visualization/videos).
