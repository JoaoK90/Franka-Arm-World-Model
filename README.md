# Franka Arm World Model

World-model predictive control (CEM + MPC) for 2D tabletop block pushing with a **Franka Emika Panda** arm in MuJoCo.

See [docs/ROADMAP.md](docs/ROADMAP.md) for the project roadmap: position-based MLP world model + CEM first, followed by DINO-WM + Visual MPC with human perturbations.

## Repository Structure

```text
Franka-Arm-World-Model/
├── assets/
│   ├── franka_emika_panda/    # Franka Panda MJCF model (MuJoCo Menagerie)
│   └── franka_table.xml       # Tabletop scene, cameras, block, and goal marker
├── sim/                       # Simulation utilities and task logic
│   ├── config.py              # Paths, physical conventions, and camera crop settings
│   ├── robot.py               # Scene loader, IK solver, state helpers, smooth control
│   ├── policy.py              # Mixed pushing policy and episode runner
│   ├── camera.py              # Dataset cameras: rendering, crop + resize, point projection
│   └── utils.py               # PNG image writer
├── models/                    # World model architectures and encoders
│   ├── device.py              # Torch device selection (CUDA → Apple MPS → CPU)
│   ├── mlp_wm.py              # Residual MLP world model on 6D tabletop states
│   └── dino_encoder.py        # Frozen DINOv2 ViT-S/14 encoder and preprocessing
├── planning/                  # Trajectory optimizers
│   └── cem.py                 # Vectorized Cross-Entropy Method (CEM) planner
├── scripts/                   # CLI entry points
│   ├── demos/                 # Viewer, scripted demos, live MPC, camera renders
│   │   ├── view_scene.py
│   │   ├── move_demo.py
│   │   ├── explore.py
│   │   ├── run_mpc.py
│   │   ├── render_cameras.py
│   │   └── generate_renders.py
│   ├── data/                  # Dataset collection and validation
│   │   ├── collect_positions.py
│   │   ├── check_dataset.py
│   │   ├── collect_images.py
│   │   └── check_images.py
│   ├── train/                 # Training scripts
│   │   └── train_mlp.py
│   └── eval/                  # Evaluation benchmarks
│       ├── eval_mlp.py
│       ├── eval_cem.py
│       └── encoder_test.py
├── docs/                      # Roadmap and architecture diagrams
├── data/                      # (gitignored) Collected datasets
├── checkpoints/               # (gitignored) Saved model weights
├── renders/                   # (gitignored) Generated renders and plots
├── requirements.txt
└── README.md
```

## Setup

Using `uv`:

```bash
uv venv --python 3.12
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Optional: For NVIDIA GPU, install PyTorch with CUDA:
uv pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install dependencies
uv pip install -r requirements.txt
```

## Quick Start

```bash
# Note: For macOS, replace `python` with `mjpython` for scripts that open a live viewer window.

# 1. Inspect the 3D scene and scripted demos
python scripts/demos/view_scene.py
python scripts/demos/move_demo.py
python scripts/demos/explore.py --seed 0

# 2. Render camera views into renders/cameras/ and renders/overhead/
python scripts/demos/render_cameras.py
python scripts/demos/generate_renders.py

# 3. Collect and validate the position dataset
python scripts/data/collect_positions.py --episodes 1000
python scripts/data/check_dataset.py

# 3b. Collect and validate the two-view image dataset (pilot first; the full run takes ~20 min)
python scripts/data/collect_images.py --episodes 50 --out data/img_pilot
python scripts/data/check_images.py --dir data/img_pilot --gifs 5
python scripts/data/collect_images.py --episodes 1000
python scripts/data/check_images.py

# 4. Train and evaluate the position-based MLP world model
python scripts/train/train_mlp.py
python scripts/eval/eval_mlp.py

# 5. Run interactive closed-loop MPC and benchmark CEM
python scripts/demos/run_mpc.py
python scripts/eval/eval_cem.py

# 6. Evaluate the DINOv2 encoder pipeline
python scripts/eval/encoder_test.py
```

## Shared Conventions (`sim/config.py`)

- **World frame:** robot base at `(0, 0, 0)`, tabletop at `z = 0`, `x` forward, units in meters.
- **Workspace:** `x ∈ [0.35, 0.75] m`, `y ∈ [-0.22, 0.22] m`.
- **Gripper:** closed, pointing down at height `z = 0.025 m`.
- **Action:** 2D Cartesian delta `(dx, dy)` clipped to `±0.025 m`, executed over `0.3 s`.
- **Cameras:** `overhead` (lab-like top view, crop `(130:410, 180:460)`) and `front` (side view, crop `(189:419, 258:488)`), both rendered at `640×480` (`DATASET_CAMERAS`).
- **Image dataset:** `data/img_dataset/ep_XXXX.npz` holds the position fields plus `images_overhead` and `images_front` (`(T+1, 224, 224, 3)` uint8, frame `t` shows state `t`). It uses the same seeds as the position dataset, so the trajectories are identical. Frames are already cropped: encode them with `DinoEncoder.encode_images(images, crop=None)`. While pushing, the arm hides most of the block in the overhead view (median 10% visible) but rarely in the front view (median 97%); the two views often cover each other's occlusions.
- **Vision pipeline:** `dinov2_vits14` on workspace crop `(130:410, 180:460)` resized to `224×224`, pooled to an `8×8` token grid (`64 × 384`); green goal marker radius `0.038 m`.
