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
│   ├── dino_wm.py             # DINO-WM token predictor (frame-causal transformer)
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
│   │   ├── check_images.py
│   │   └── encode_tokens.py
│   ├── train/                 # Training scripts
│   │   ├── train_mlp.py
│   │   └── train_dino_wm.py
│   └── eval/                  # Evaluation benchmarks
│       ├── eval_mlp.py
│       ├── eval_cem.py
│       ├── encoder_test.py
│       └── eval_dino_wm.py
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

Each step is tagged:

- **[required]** produces a dataset or checkpoint that a later step reads.
- **[check]** validates the previous step's output; recommended, but nothing reads its result.
- **[optional]** viewers, renders and benchmarks; skip them to get to the next milestone faster.

On macOS, use `mjpython` instead of `python` for scripts that open a live viewer window.

```bash
# 1. [optional] Inspect the 3D scene and scripted demos
python scripts/demos/view_scene.py
python scripts/demos/move_demo.py
python scripts/demos/explore.py --seed 0

# 2. [optional] Render camera views into renders/cameras/ and renders/overhead/
python scripts/demos/render_cameras.py
python scripts/demos/generate_renders.py

# 3. Position dataset (5,000 episodes: it also defines the train/val/test split every model uses)
python scripts/data/collect_positions.py --episodes 5000      # [required]
python scripts/data/check_dataset.py                          # [check]

# 4. Image dataset from the front camera (same seeds, so same trajectories; ~3 min for 1,000 episodes)
python scripts/data/collect_images.py --episodes 50 --out data/img_pilot   # [optional] pilot
python scripts/data/check_images.py --dir data/img_pilot --gifs 5         # [optional] pilot
python scripts/data/collect_images.py --episodes 1000         # [required]
python scripts/data/check_images.py                           # [check]

# 5. Position-based MLP world model (the baseline DINO-WM is compared against)
python scripts/train/train_mlp.py --epochs 100                # [required]
cp checkpoints/mlp_wm.pt checkpoints/mlp_pos5000_e100.pt      # [required] frozen baseline
python scripts/eval/eval_mlp.py --ckpt checkpoints/mlp_pos5000_e100.pt   # [check]

# 6. [optional] CEM planner: live MPC and benchmarks
python scripts/demos/run_mpc.py
python scripts/eval/eval_cem.py
python scripts/eval/eval_cem.py --suite hard --trials 50 --ee-shaping 0   # block-only cost, like the visual cost

# 7. [optional] Evaluate the DINOv2 encoder (cost curve, probes, real frames)
python scripts/eval/encoder_test.py --dataset data/img_dataset

# 8. DINO-WM: encode frames once, train the token predictor, compare with the MLP
python scripts/data/encode_tokens.py                          # [required] ~1 min, ~1.5 GB
python scripts/train/train_dino_wm.py                         # [required] ~20 min (30 epochs)
python scripts/eval/eval_dino_wm.py                           # [check]
```

## Shared Conventions (`sim/config.py`)

- **World frame:** robot base at `(0, 0, 0)`, tabletop at `z = 0`, `x` forward, units in meters.
- **Workspace:** `x ∈ [0.35, 0.75] m`, `y ∈ [-0.22, 0.22] m`.
- **Gripper:** closed, pointing down at height `z = 0.025 m`.
- **Action:** 2D Cartesian delta `(dx, dy)` clipped to `±0.025 m`, executed over `0.3 s`.
- **Cameras:** `front` (side view, crop `(189:419, 258:488)`) is the vision camera (`VISION_CAMERA`) used by the image dataset, the encoder and visual MPC. `overhead` (lab-like top view, crop `(130:410, 180:460)`) is kept for visualization only: while pushing, the arm hides most of the block from it. Both render at `640×480`.
- **Image dataset:** `data/img_dataset/ep_XXXX.npz` holds the position fields plus `images_front` (`(T+1, 224, 224, 3)` uint8, frame `t` shows state `t`). It uses the same seeds as the position dataset, so the trajectories are identical. Frames are already cropped: encode them with `DinoEncoder.encode_images(images, crop=None)`. While pushing, the block stays visible from the front camera (median 96% of its pixels), but the side view compresses depth (`y`) about 2×.
- **Vision pipeline:** `dinov2_vits14` on the front-camera crop `(189:419, 258:488)` resized to `224×224`; pooled to an `8×8` token grid (`64 × 384`), which locates the block on real pushing frames to 1.02 cm RMSE (0.71 cm median), close to the full `16×16` grid (0.88 cm, 0.56 cm median) with a quarter of the tokens; green goal marker radius `0.038 m`.
