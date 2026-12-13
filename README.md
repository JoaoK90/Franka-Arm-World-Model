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
├── scripts/                   # Runnable CLI scripts
│   ├── demos/                 # Interactive viewer, demos, and camera renders
│   │   ├── view_scene.py
│   │   ├── move_demo.py
│   │   ├── explore.py
│   │   ├── render_cameras.py
│   │   └── generate_renders.py
│   └── data/                  # Dataset collection and validation
│       ├── collect_positions.py
│       └── check_dataset.py
├── docs/                      # Roadmap and diagrams
├── data/                      # (gitignored) Collected datasets
├── renders/                   # (gitignored) Camera renders (cameras/, overhead/)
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

uv pip install -r requirements.txt
```

## Quick Start

```bash
# Inspect the 3D scene interactively
python scripts/demos/view_scene.py

# Run the scripted pushing demo
python scripts/demos/move_demo.py

# Render "overhead" and "front" camera views into renders/cameras/
python scripts/demos/render_cameras.py

# Generate the 6x8 overhead grid into renders/overhead/
python scripts/demos/generate_renders.py

# Watch one exploration episode (75% noisy pushes, 25% smooth random walk)
python scripts/demos/explore.py --seed 0

# Collect a 200-episode pilot position dataset and validate it
python scripts/data/collect_positions.py --episodes 200
python scripts/data/check_dataset.py
```

## Shared Simulation Conventions (`sim/config.py`)

- **World frame:** robot base at `(0, 0, 0)`, tabletop at `z = 0`, `x` forward, units in meters.
- **Workspace:** `x ∈ [0.35, 0.75] m`, `y ∈ [-0.22, 0.22] m`.
- **Gripper:** closed, pointing down, tip height `z = 0.025 m` (gravity compensation enabled).
- **Action:** 2D Cartesian delta `(dx, dy)` clipped to `±0.025 m`, executed over `0.3 s` (`0.15 s` ramp + `0.15 s` hold).
- **Cameras:** `overhead` (dataset camera, `640×480`) and `front` (visualization/videos).
