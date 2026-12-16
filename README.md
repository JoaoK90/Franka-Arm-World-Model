# Franka Arm World Model

![The robot's camera view, what the world model imagines 1 and 10 pushes ahead, and the goal image](renders/final/imagination/final/hard_task00_win.gif)

*A hard task solved by the final model. From left: camera, the same frame decoded from its DINOv2 tokens, the frames the model imagines 1 and 10 pushes ahead, and the goal image.*

A simulated Franka Emika Panda arm learns to push a red block to a goal on a table. It learns a world model that predicts what each push will do, imagines many push sequences with it, executes the first push of the best one and plans again. If someone moves the block, it replans from what it sees.

The project covers the whole pipeline in MuJoCo:

- **Data:** collection of pushing and free-motion episodes.
- **Stage 1, positions:** an MLP world model on the true gripper and block positions.
- **Stage 2, images:** DINO-WM, a transformer that predicts frozen DINOv2 tokens of the camera frames, so the robot plans from camera frames toward a goal image.
- **Planning and evaluation:** CEM with model-predictive control, tested on standard tasks, hard tasks and a block moved mid-task.

The final image-based model solves 100% of the standard and hard tasks and 97% with the block moved ([Results](#results)). It runs in simulation only, with a single block; the visual planner also uses the arm's own gripper position and a probe trained with simulator positions.

[docs/ROADMAP.md](docs/ROADMAP.md) tracks how the project got here.

## Repository structure

```text
Franka-Arm-World-Model/
├── assets/
│   ├── franka_emika_panda/    # Franka Panda MJCF model (MuJoCo Menagerie)
│   └── franka_table.xml       # Tabletop scene, cameras, block and goal marker
├── sim/                       # Simulation
│   ├── config.py              # Paths, physical conventions, camera crop settings
│   ├── robot.py               # Scene loader, IK solver, state helpers, smooth control
│   ├── policy.py              # Scripted pushing policy that collects the datasets
│   ├── camera.py              # Camera rendering, crop + resize, pixel <-> table projection
│   ├── env.py                 # Benchmark task suites and the pushing environment
│   └── utils.py               # PNG and GIF writers
├── models/                    # Networks
│   ├── mlp_wm.py              # Stage 1: residual MLP world model on positions
│   ├── dino_encoder.py        # Frozen DINOv2 ViT-S/14 encoder
│   ├── dino_wm.py             # Stage 2: DINO-WM token predictor (transformer)
│   ├── probe.py               # Token probe: reads gripper and block positions out of tokens
│   ├── decoder.py             # Token decoder: tokens back to an image, for visualization
│   ├── splits.py              # Train/val/test split by episode, shared by every model
│   └── device.py              # Torch device selection (CUDA, Apple MPS, CPU) and AMP dtype (bf16 / Turing fp16)
├── planning/
│   ├── cem.py                 # Vectorized Cross-Entropy Method planner and the position cost
│   ├── mpc.py                 # MPC agent and the closed-loop trial runner of every benchmark
│   ├── visual_mpc.py          # Visual MPC: camera observer, goal image, DINO-WM adapter
│   └── costs.py               # Costs on imagined tokens (contact cost, goal-image cost)
├── scripts/
│   ├── demos/                 # Scene viewer, live MPC, imagination GIFs, camera renders
│   ├── data/                  # Dataset collection, checks and token encoding
│   ├── train/                 # MLP, token probe, DINO-WM and decoder training
│   ├── eval/                  # Model accuracy and planning benchmarks
│   └── final_run.py           # The whole final pipeline, from data to results
├── checkpoints/               # Trained weights (versioned)
├── results/final/             # Benchmark results (JSON per task) and summary.md
├── renders/                   # Plots and GIFs
├── data/                      # Datasets (not versioned; the final run rebuilds them)
├── docs/                      # Roadmap
└── requirements.txt
```

## Results

Every controller runs the same tasks, with at most 60 pushes per task. A task succeeds when the block ends within 2 cm of the goal.

- **Hard:** 100 tasks. The goal is 18–30 cm away and back toward the robot, so the gripper first has to go around the block.
- **Standard:** 50 tasks. The goal is 6–24 cm away, in any direction.
- **Block moved:** 30 hard tasks where the block is teleported to a random spot at step 15.

| Controller | Hard | Standard | Block moved | Mean pushes, hard | Planning per step |
|---|---|---|---|---|---|
| Stage 1: position MLP, exact positions | 100% | 100% | 100% | 20.3 | 14 ms |
| **Stage 2: final DINO-WM** | **100%** | **100%** | **97%** | **25.4** | **0.22 s** |
| Final DINO-WM with the gripper position as input | 100% | 96% | 100% | 25.3 | 0.23 s |
| Earlier small DINO-WM | 77% | 90% | 77% | 42.4 | 0.22 s |

Planning times are on one NVIDIA L4 GPU, with 256 sampled plans × 10 steps and 4 CEM iterations. The MLP's block-moved test used all 100 hard tasks.

**Prediction accuracy.** The table gives the error of the block position read out of tokens predicted K pushes ahead, in cm, on 375 test episodes. The probe that reads the position is itself off by about 0.73 cm on real tokens, so most of the error left comes from the probe, not from the world model.

| Model | K = 1 | K = 5 | K = 10 | K = 10, block moving |
|---|---|---|---|---|
| Earlier small DINO-WM | 0.74 | 1.00 | 1.46 | 2.12 |
| Final DINO-WM | 0.69 | 0.80 | 1.04 | 1.35 |
| Final DINO-WM with gripper input | 0.69 | 0.79 | 1.00 | 1.31 |

For reference, the position MLP is off by 0.52 cm at K = 10. Assuming the block never moves gives 5.79 cm.

**What the results show:**

- From camera frames, the final model matches the position MLP on every suite and needs about 5 more pushes on hard tasks.
- Compared with the earlier small model, it was trained on 5× the pushing data and twice the free-motion data, with a 5-step rollout loss. Its 10-step error is 29% lower.
- Giving the model the gripper position as input brings no clear gain, because the arm is already visible in the tokens.
- Reading the goal from red pixels works as well as the exact goal: 100% against 99% on hard tasks.
- The token decoder reconstructs frames at 37.7 dB PSNR. It is only used to look at what the model imagines, never for planning.

**Limitations:**

- The cost is a position cost read out of imagined tokens, not a pixel-only cost. It uses a probe trained with simulator positions, the robot's own gripper position and a red-pixel detector for the goal.
- The task seed is the one the cost settings were tuned on. A fresh seed would be a stricter test.

`results/final/summary.md` has every number, including the median final distance and the error of each goal reading.

## How it works

- **Data:** a scripted policy pushes the block with noise and sometimes moves at random. There are 5,000 pushing episodes (148k pushes) and 2,000 free-motion episodes, where the gripper mostly moves without touching the block. Each episode records positions and 224×224 front-camera frames, and the split into train, validation and test sets is by episode.
- **Stage 1:** the MLP maps the state (gripper x, y; block x, y; block angle as cos, sin) and a push to the change of state. CEM samples push sequences, imagines them with the model and keeps the best. MPC then executes one push and replans.
- **Stage 2:** frozen DINOv2 turns each frame into 16×16 tokens, averaged down to 8×8 tokens of 384 numbers. DINO-WM is a 0.9M-parameter transformer that predicts the next tokens from the current tokens and the push. The planner is the same as in Stage 1.
- **Contact cost:** comparing imagined tokens with the goal image's tokens solves no task. The arm covers far more tokens than the block, so the planner copies the arm's pose and leaves the block. The contact cost scores positions instead:
  - the probe reads the block's position out of the imagined tokens;
  - the gripper position comes from the robot's own commands;
  - the goal position comes from the red pixels of the goal image and the known camera;
  - imagined block motion only counts while the gripper is within 8 cm and pushing, so the planner can't exploit model errors.

## Setup

Python 3.12:

```bash
pip install -r requirements.txt
# NVIDIA GPU: install the CUDA build of PyTorch, e.g.
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

On macOS, use `mjpython` instead of `python` for scripts that open a viewer window.

## Quick start

The trained models are in `checkpoints/`, so these commands work from a fresh clone without any dataset. DINOv2 downloads itself on the first run.

```bash
python scripts/demos/view_scene.py                               # the scene
python scripts/demos/run_mpc.py                                  # Stage 1, live
python scripts/eval/eval_visual_mpc.py --suite hard --trials 10  # Stage 2 benchmark
python scripts/demos/run_visual_mpc.py --suite hard --task 3     # Stage 2, live: drag block to perturb (--once to exit; screen-only goal/workspace)
python scripts/demos/visualize_imagination.py                    # imagination GIFs
```

The visual scripts use the final model and the contact cost by default. Add `--help` to any script to see its options.

To rebuild everything (data, probe, both final models, decoder, benchmarks and summary):

```bash
python scripts/final_run.py --quick all   # checks the whole pipeline on tiny data
python scripts/final_run.py all           # the real run
```

Each step skips outputs that already exist, so a failed run can simply be restarted. `python scripts/final_run.py --list` shows the steps, which can also run one at a time.

| Checkpoint | Model |
|---|---|
| `mlp_pos5000_e100.pt` | Stage 1 position MLP |
| `dino_wm_final.pt`, `token_probe_final.pt` | final DINO-WM and its token probe |
| `dino_wm_final_proprio.pt` | final DINO-WM with the gripper position as input |
| `token_decoder.pt` | token decoder |
| `dino_wm_small.pt`, `token_probe_2k.pt` | earlier small DINO-WM and its probe |
| `dino_wm_ms5k.pt` | earlier 11M-parameter DINO-WM |

## Conventions (`sim/config.py`)

- **World frame:** robot base at `(0, 0, 0)`, tabletop at `z = 0`, `x` forward, meters.
- **Workspace:** `x ∈ [0.35, 0.75] m`, `y ∈ [-0.22, 0.22] m`. The gripper stays closed, pointing down, at `z = 0.025 m`.
- **Action:** a 2D push `(dx, dy)` clipped to `±0.025 m` per axis, executed over `0.3 s`.
- **Vision:** the `front` camera, cropped at `(189:419, 258:488)` and resized to `224×224`. The `overhead` camera is for visualization only, because the arm hides the block from it while pushing.
