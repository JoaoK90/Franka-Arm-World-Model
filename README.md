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
│   ├── env.py                 # Benchmark task suites and the pushing environment every controller runs in
│   └── utils.py               # PNG and GIF writers
├── models/                    # World model architectures and encoders
│   ├── device.py              # Torch device selection (CUDA → Apple MPS → CPU)
│   ├── mlp_wm.py              # Residual MLP world model on 6D tabletop states
│   ├── dino_wm.py             # DINO-WM token predictor (frame-causal transformer)
│   ├── dino_encoder.py        # Frozen DINOv2 ViT-S/14 encoder and preprocessing
│   ├── probe.py               # Token probe: reads (gripper, block) positions out of DINOv2 tokens
│   ├── decoder.py             # Token decoder: DINOv2 tokens back to an image, to look at imagined frames
│   └── splits.py              # Episode train/val/test split shared by every model
├── planning/                  # Trajectory optimizers and controllers
│   ├── cem.py                 # Vectorized Cross-Entropy Method (CEM) planner and the position cost
│   ├── mpc.py                 # MPC agent and the closed-loop trial runner shared by all benchmarks
│   ├── visual_mpc.py          # Visual MPC: camera observer, goal image, DINO-WM planning adapter
│   └── costs.py               # CEM costs on imagined tokens (goal-image tokens, probe positions)
├── scripts/                   # CLI entry points
│   ├── demos/                 # Viewer, scripted demos, live MPC, camera renders
│   │   ├── view_scene.py
│   │   ├── move_demo.py
│   │   ├── explore.py
│   │   ├── run_mpc.py
│   │   ├── run_visual_mpc.py
│   │   ├── visualize_imagination.py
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
│   │   ├── train_probe.py
│   │   ├── train_dino_wm.py
│   │   └── train_decoder.py
│   ├── eval/                  # Evaluation benchmarks
│   │   ├── eval_mlp.py
│   │   ├── eval_cem.py
│   │   ├── encoder_test.py
│   │   ├── eval_dino_wm.py
│   │   └── eval_visual_mpc.py
│   └── final_run.py           # The final run: data, probe, two planning models, decoder, benchmarks, summary
├── docs/                      # Roadmap and architecture diagrams
├── data/                      # (gitignored) Collected datasets and tokens
├── checkpoints/               # Trained weights: the MLP baseline, both DINO-WMs and the token probe are versioned
├── results/                   # Benchmark JSONs and summary tables of the final run
├── renders/                   # Plots and renders of the reference runs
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

The repository ships the trained models the later steps read, so the training commands can be skipped:

- `checkpoints/mlp_pos5000_e100.pt`: the position MLP (step 5)
- `checkpoints/dino_wm_ms5k.pt`: the DINO-WM trained on 5,000 episodes (step 8)
- `checkpoints/dino_wm_final_a.pt` and `checkpoints/token_probe_final.pt`: the final planning model and its token probe, the defaults of visual MPC (step 9, "Final run")
- `checkpoints/dino_wm_final_b.pt`: the final model's variant with the gripper position as input ("Final run")
- `checkpoints/token_decoder.pt`: the token decoder that turns imagined tokens back into images ("Final run")
- `checkpoints/dino_wm_small.pt` and `checkpoints/token_probe_2k.pt`: the earlier small planning model and its probe (step 10; row `ref` of the final run)

The visual MPC benchmark and demos (step 9) run from a fresh clone with these files alone: they need no dataset (DINOv2 downloads itself on the first run). The datasets are not versioned: steps 3, 4 and the token encoding in step 8 rebuild them.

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

# 4. Image dataset from the front camera (same seeds, so same trajectories; ~3 min per 1,000 episodes, 2.4 GB)
python scripts/data/collect_images.py --episodes 50 --out data/img_pilot   # [optional] pilot
python scripts/data/check_images.py --dir data/img_pilot --gifs 5         # [optional] pilot
python scripts/data/collect_images.py --episodes 5000 --out data/img_dataset_5k   # [required]
python scripts/data/check_images.py --dir data/img_dataset_5k                     # [check]

# 5. Position-based MLP world model (the baseline DINO-WM is compared against)
python scripts/train/train_mlp.py --epochs 100                # [required]
cp checkpoints/mlp_wm.pt checkpoints/mlp_pos5000_e100.pt      # [required] frozen baseline
python scripts/eval/eval_mlp.py --ckpt checkpoints/mlp_pos5000_e100.pt   # [check]

# 6. [optional] CEM planner: live MPC and benchmarks
python scripts/demos/run_mpc.py
python scripts/eval/eval_cem.py
python scripts/eval/eval_cem.py --suite hard --trials 50 --ee-shaping 0   # block-only cost, like the visual cost

# 7. [optional] Evaluate the DINOv2 encoder (cost curve, probes, real frames)
python scripts/eval/encoder_test.py --dataset data/img_dataset_5k --dataset-frames 30000

# 8. DINO-WM: encode frames once, train the token predictor with the multi-step loss, compare with the MLP
python scripts/data/encode_tokens.py --images data/img_dataset_5k --out data/token_dataset_5k   # [required] ~5 min, 7.1 GB
python scripts/train/train_dino_wm.py --data data/token_dataset_5k --rollout-steps 3 --epochs 30 \
    --out checkpoints/dino_wm_ms5k.pt --plot renders/dino_wm_ms5k_loss.png                     # [optional] ~5.5 h, weights shipped
python scripts/eval/eval_dino_wm.py --ckpt checkpoints/dino_wm_ms5k.pt \
    --data data/token_dataset_5k --plot renders/dino_wm_ms5k_eval.png                           # [check]

# 9. [optional] Visual MPC: CEM plans with DINO-WM from camera frames toward a goal image (costs below).
#    The defaults are the final configuration: dino_wm_final_a.pt and token_probe_final.pt, contact cost, goal read
#    by the red-pixel detector, gripper from kinematics, 256 samples x 4 iterations (~0.2 s per MPC step on a GPU)
python scripts/eval/eval_visual_mpc.py --suite hard --trials 10
python scripts/eval/eval_visual_mpc.py --suite standard --trials 10 --cost token          # goal-image token cost
python scripts/eval/eval_visual_mpc.py --ckpt checkpoints/dino_wm_small.pt --probe checkpoints/token_probe_2k.pt \
    --goal-from image --gripper-from probe --suite hard --trials 10                        # the earlier small model's setup
python scripts/demos/run_visual_mpc.py --suite hard --task 3              # live viewer; drag the block to perturb it
python scripts/demos/visualize_imagination.py --trials 3                  # GIFs: camera | decoded | imagined +1 | +10 | goal

# 10. [optional] Retrain the small planning model and its probe (shipped as dino_wm_small.pt and token_probe_2k.pt):
#     the first 1,000 episodes plus free-motion data (the gripper often far from the block), the probe-space loss
#     and history 1 (0.9M parameters; training ~2 h in two stages). The outputs go to dino_wm.pt and
#     token_probe.pt, so the shipped files stay untouched; the dino_wm_ms5k.pt numbers in docs/ROADMAP.md use this probe too
python scripts/data/collect_images.py --episodes 1000 --out data/img_dataset                  # 0.5 GB
python scripts/data/encode_tokens.py --images data/img_dataset --out data/token_dataset       # 1.5 GB
python scripts/data/collect_images.py --episodes 1000 --push-prob 0.3 --start-seed 1000 --out data/img_dataset_free
python scripts/data/encode_tokens.py --images data/img_dataset_free --pos data/img_dataset_free --out data/token_dataset_free
python scripts/train/train_probe.py --data data/token_dataset --extra-data data/token_dataset_free
python scripts/train/train_dino_wm.py --data data/token_dataset --extra-data data/token_dataset_free \
    --probe checkpoints/token_probe.pt --history 1 --d-model 128 --depth 4 --heads 4 --dropout 0 --rollout-steps 3 --epochs 20
python scripts/train/train_dino_wm.py --data data/token_dataset --extra-data data/token_dataset_free \
    --probe checkpoints/token_probe.pt --history 1 --d-model 128 --depth 4 --heads 4 --dropout 0 --rollout-steps 3 --epochs 20 \
    --init checkpoints/dino_wm.pt --lr 1e-4 --warmup-steps 200       # second stage: 20 more epochs at a lower LR
python scripts/eval/eval_visual_mpc.py --ckpt checkpoints/dino_wm.pt --probe checkpoints/token_probe.pt \
    --cost contact --suite hard --trials 50 --samples 256 --iters 4

# 11. [optional] Final run: every step of the final comparison in one script (see "Final run" below)
python scripts/final_run.py --quick all          # [check] the whole pipeline on tiny data, ~5 min
python scripts/final_run.py all                  # data, probe, models A and B, decoder, benchmarks, summary
```

Training saves a checkpoint every 5 epochs (`<name>_eNNN.pt`) and can resume from one with `--init <checkpoint> --start-epoch <N+1>`. It pauses while the GPU is above 83 °C (`--max-gpu-temp`). The training time above is for a single consumer GPU (about 11 min per epoch).

Reference results for `dino_wm_ms5k.pt` on the 375 test episodes: the block position read from predicted tokens is off by 0.79 cm after 3 steps and 1.20 cm after 10 steps (the MLP is off by 0.17 and 0.52 cm; copying the current frame by 2.39 and 5.79 cm). About 0.73 cm of that is the floor of the probe that reads the block position from tokens.

Visual MPC with `dino_wm_ms5k.pt` and the token cost solves 0 of 10 tasks on both suites (`renders/visual_mpc_ms5k_standard.png`, `renders/visual_mpc_ms5k_hard.png`). The arm moves to its pose in the goal image, but the block barely moves: the block covers only 2–3 of the 64 tokens, so matching the arm lowers the cost far more than pushing the block. The other costs (`--cost`):

- `weighted` keeps the goal image but weights the tokens that change when only the block moves (the block now and at the goal); all other tokens get `--weight-floor` (0.02).
- `probe` replaces the image cost with positions the token probe (`token_probe_2k.pt`, `--probe`) reads from the imagined tokens: the block's distance to the goal, plus a pull of the gripper toward the spot behind the block (`--ee-shaping` 0.15; 0 = block only). The goal position is read out of the goal image; `--goal-from true` gives the exact one. With `--ee-shaping 0 --goal-from true` it separates the world model's quality from the image cost's.
- `contact` is `probe` with a contact prior: imagined block motion only counts while the gripper is within 8 cm and pushes it, so the planner cannot exploit a model that moves the block without contact. With `dino_wm_ms5k.pt` it solves 9 of the first 10 hard tasks, at about 40 s per MPC step on an M-series Mac; docs/ROADMAP.md has the full results.

Two options of the probe costs replace a learned reading with information the robot has anyway:

- `--goal-from pixels` reads the goal position out of goal images with the red-pixel detector (`sim.camera.red_block_mask`) and the known camera (`sim.camera.image_to_table`), with the arm parked or at its start pose so the whole block is in view. Over the first 100 hard and 50 standard tasks it is off by 0.30 and 0.29 cm on average (at most 0.79 cm), against 1.04 and 0.82 cm (at most 2.64 cm) for the probe reading the goal image. No learned model is involved; the block was never hidden in both goal images.
- `--gripper-from kinematics` takes the gripper positions from the commanded position plus the plan's actions, clipped to the workspace, instead of the probe: the robot knows its own gripper, and the contact prior then judges contact from where the gripper really is.

## Final run

`scripts/final_run.py` runs the final comparison as a list of steps. Each step skips outputs that already exist, so a failed step can be run again, and `--quick` runs every step on tiny data into separate folders (`*/final_quick`) to check the pipeline before the real run.

| Step | What it does | Output |
|---|---|---|
| `data` | 5,000 pushing episodes (positions, images, tokens; collected only if missing) and 2,000 free-motion episodes (`--push-prob 0.3`, seeds from 5000) | `data/` |
| `probe` | token probe on both datasets | `checkpoints/token_probe_final.pt` |
| `train-a`, `train-b` | the small model's recipe (history 1, 0.9M parameters, probe-space loss, two stages of 20 epochs) on both datasets with a 5-step rollout loss; B also gets the gripper position as input (`--proprio`) | `checkpoints/dino_wm_final_{a,b}.pt` |
| `decoder` | token decoder on the free-motion frames | `checkpoints/token_decoder.pt` |
| `model-eval` | prediction error of the shipped small model and of A and B on the pushing test episodes | `results/final/model_*.json` |
| `eval-<row>` | one benchmark row: 100 hard, 50 standard and 30 hard tasks with the block teleported at step 15 | `results/final/<row>_*.json` |
| `viz` | imagination GIFs of A and B on 3 hard tasks | `renders/final/imagination/` |
| `summary` | tables of every result | `results/final/summary.md` |

Benchmark rows (contact cost, 256 samples × 4 iterations): `mlp` (position MLP, shaped cost), `ref` (shipped small model and probe), `ref_pix` (+ goal from red pixels), `ref_kin` (+ gripper from kinematics), `a` and `b` (the new models with both), and `a_true`, `b_true` (exact goal, hard only), so each change shows its own effect.

### Results

`results/final/summary.md` holds every table, `results/final/*.json` the per-task results and `renders/final/` the plots and imagination GIFs. Success = block within 2 cm of the goal; all rows run the same tasks.

| Row | Hard (100) | Standard (50) | Hard + perturbation (30) | Mean final distance, hard | Mean steps, hard |
|---|---|---|---|---|---|
| `mlp`: position MLP, true positions, shaped cost | 100% | 100% | 100% (all 100 tasks) | 1.12 cm | 20.3 |
| `ref`: earlier small model, goal and gripper read by its probe | 77% | 90% | 77% | 2.36 cm | 42.4 |
| `ref_pix`: `ref` with the goal from red pixels | 61% | 90% | 83% | 3.43 cm | 45.2 |
| `ref_kin`: `ref_pix` with the gripper from kinematics | 69% | 84% | 63% | 3.60 cm | 43.6 |
| **`a`: final model, goal from red pixels, gripper from kinematics** | **100%** | **100%** | **97%** | **1.19 cm** | **25.4** |
| `b`: `a` with the gripper position as model input | 100% | 96% | 100% | 1.16 cm | 25.3 |
| `a_true`: `a` with the exact goal | 99% | – | – | 1.35 cm | 26.5 |
| `b_true`: `b` with the exact goal | 100% | – | – | 1.15 cm | 24.7 |

Block position read from tokens predicted K steps ahead, pushing test episodes (cm):

| Model | K = 1 | K = 5 | K = 10 | K = 10, block moving | K = 10, block still (imagined drift) |
|---|---|---|---|---|---|
| `dino_wm_small.pt` | 0.74 | 1.00 | 1.46 | 2.12 | 0.94 |
| `dino_wm_final_a.pt` | 0.69 | 0.80 | 1.04 | 1.35 | 0.81 |
| `dino_wm_final_b.pt` | 0.69 | 0.79 | 1.00 | 1.31 | 0.80 |

- From camera frames alone, the final model matches the position MLP's success on every suite (100% hard and standard, 97% against 100% with a perturbation) and needs 25 steps on the hard tasks, against 20 for the MLP and 42 for the earlier small model. Its predictions 10 steps ahead are off by 29% less than the small model's, 36% less while the block moves: 5,000 pushing episodes instead of 1,000 and a 5-step rollout loss.
- With the final probe, the goal read from red pixels is as good as the exact goal (100% against 99%). With the earlier probe, neither exact reading helps: the goal from red pixels lowers hard success from 77% to 61%, mostly through tasks that stop 2–4 cm from the goal, and the gripper from kinematics then gives a mixed result (69% hard, but lower on standard and with a perturbation). That probe misreads the block the same way in the final scene, in the goal image and next to its own gripper reading, so its errors cancel as long as every position comes from it; mixing in exact positions exposes them.
- The gripper position as model input (`b`) gives no measurable gain: the arm is already in the tokens.
- The token decoder reconstructs validation frames at 37.7 dB PSNR, so the imagination GIFs show the scenes the model predicts with little decoder error.
- The cost uses a probe trained with simulator positions (in training and planning), the robot's own gripper position, and a hand-written red-pixel detector for the goal: it is a position cost read out of imagined DINOv2 tokens, not a pixel-only cost. The tasks (seed 100) are those the cost settings were developed on; a fresh task seed is the stricter test.

## Shared Conventions (`sim/config.py`)

- **World frame:** robot base at `(0, 0, 0)`, tabletop at `z = 0`, `x` forward, units in meters.
- **Workspace:** `x ∈ [0.35, 0.75] m`, `y ∈ [-0.22, 0.22] m`.
- **Gripper:** closed, pointing down at height `z = 0.025 m`.
- **Action:** 2D Cartesian delta `(dx, dy)` clipped to `±0.025 m`, executed over `0.3 s`.
- **Cameras:** `front` (side view, crop `(189:419, 258:488)`) is the vision camera (`VISION_CAMERA`) used by the image dataset, the encoder and visual MPC. `overhead` (lab-like top view, crop `(130:410, 180:460)`) is kept for visualization only: while pushing, the arm hides most of the block from it. Both render at `640×480`.
- **Image dataset:** `data/img_dataset_5k/ep_XXXX.npz` holds the position fields plus `images_front` (`(T+1, 224, 224, 3)` uint8, frame `t` shows state `t`). It uses the same seeds as the position dataset, so the trajectories are identical. Frames are already cropped: encode them with `DinoEncoder.encode_images(images, crop=None)`. While pushing, the block stays visible from the front camera (median 96% of its pixels), but the side view compresses depth (`y`) about 2×.
- **Vision pipeline:** `dinov2_vits14` on the front-camera crop `(189:419, 258:488)` resized to `224×224`; pooled to an `8×8` token grid (`64 × 384`), which locates the block on real pushing frames to 1.02 cm RMSE (0.71 cm median), close to the full `16×16` grid (0.88 cm, 0.56 cm median) with a quarter of the tokens; green goal marker radius `0.038 m`.
