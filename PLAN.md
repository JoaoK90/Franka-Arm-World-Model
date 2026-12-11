# Plan: world model + visual MPC for block pushing

Status: proposal for discussion. Owners are left blank on purpose.

## Goal and constraints

- The Franka pushes one block on the table until the scene matches a goal image. Pushing only, in 2D: the gripper stays at a fixed height and moves in x/y.
- Python + MuJoCo (+ NumPy) for simulation and data, PyTorch for the model. No LeRobot, Docker or Gaussian splatting. ROS 2 only for the real robot at the end.
- Someone may move the block while the robot works. The controller has to notice and re-plan; slow is fine.
- Method (DINO-WM): a frozen pretrained image encoder, a small transformer that predicts the next frame's features from the current features and the action, and CEM planning toward the goal image's features. MPC loop: plan, execute one action, observe, plan again.

## Current state of the repo

- `franka_table.xml`: Panda (MuJoCo Menagerie) on a table, one red 4 cm block. The dataset camera `overhead` sits on the frame at the far end of the table (x = 0.85 m, z = 0.86 m), tilted 16° toward the arm and aimed at x ≈ 0.60.
- `move_demo.py`: scripted push with a small IK solver.
- `generate_renders.py` → `renders_overhead/`: the block on a 6 × 8 grid (10 cm spacing) with the arm fixed. Useful for checking camera coverage and as a start for the encoder test. Not training data: there are no actions.
- `explore.py`: random-motion test. It doesn't save data yet, and its object list still has `green_block` / `yellow_cup`, which are no longer in the scene.

## Step 0: Shared conventions

Everything below must be the same in the encoder test, the dataset, the planner and on the real robot. Proposed values:

| Item | Proposal |
|---|---|
| Task | Block center ends within 2 cm of the goal; orientation ignored for now |
| Object | Red cube, 4 cm now; 6–8 cm if Step 1 shows it is too small (same object in the lab) |
| Workspace | Block in x 0.35–0.75 m, y −0.25–0.25 m |
| Gripper | Closed, pointing down, tip 2.5 cm above the table (fingertips ~1.6 cm) |
| Action | (dx, dy) of the gripper-tip target, world frame, at most 2.5 cm per step |
| Step timing | 0.3 s per action: the target moves for 0.15 s, then holds for 0.15 s |
| Image | 640×480 from `overhead` → crop the workspace (≈ columns 180–460, rows 120–400) → 224×224 |
| Goal image | Block at the goal, arm parked at a fixed point at pushing height on the edge of the workspace. Not the `ready` pose: the 2D actions never reach it |
| Data | One `.npz` per episode + `meta.json`; data stays out of Git |

From quick checks in sim:

- With the gripper pointing down at 2.5 cm, IK reaches the whole tip area x 0.33–0.75, y ±0.22 (error < 0.2 mm). At x = 0.80 it only reaches |y| < 0.1.
- With the Menagerie position servos the tip sags 4–8 mm below its target. `gravcomp="1"` on the arm bodies removes the sag; the real Franka compensates gravity as well.
- At the end of a step the tip lags its target by ~3 mm with the timing above, and by ~9 mm with 0.2 s steps (moving for 75 % of the step). A small lag means each image shows an almost resting arm.
- The 4 cm block is ~20 px wide in the 640×480 image. It shrinks to 7–9 px if the whole frame is resized to 224, and is 15–17 px with the crop (about one 14 px DINOv2 patch).

## Step 1: Encoder test (forward passes only, no training)

Goal: choose the frozen encoder and the image pipeline before training anything. The planning cost is a feature distance, so the question is whether that distance tracks where the block is.

Setup: PyTorch with CUDA. DINOv2 via `torch.hub`. DINOv3 weights on Hugging Face need the license accepted first.

**1.1 Render three test sets.** Extend `generate_renders.py`; apply the Step 0 crop and resize to every image.

- **A, displacement curves (~500 images).** Arm parked. Block at 5 anchors (workspace center + center of each quadrant), shifted 0, 1, 2, …, 10, 15, 20 cm in 8 directions. Plus a yaw sweep at the center, 0–90° in 10° steps.
- **B, probe set (2000 images).** Random block position and yaw; gripper tip at a random spot away from the block. Split 1500 / 500.
- **C, arm distractor (~100 images).** Block fixed; only the gripper moves, with the same directions and distances as in A.

**1.2 Candidates.** 16 combinations, a few minutes each:

- Encoder: DINOv2 ViT-S/14, ViT-S/14 with registers, ViT-B/14, DINOv3 ViT-S/16
- Input: workspace crop → 224, or whole frame → 224 (control)
- Tokens: full grid (16×16; 14×14 for DINOv3), or average-pooled to 8×8

Use last-layer patch tokens, as in DINO-WM.

**1.3 Metrics**

1. **Cost curve.** d(Δ) = squared feature difference between the shifted image and the anchor image, averaged over patches. For each anchor and direction check that d is:
   - monotonic over 0–10 cm (Spearman ≥ 0.95);
   - not flattening early: d(10 cm) ≥ 1.3 × d(5 cm).

   Also report d(1 cm) / d(10 cm). A higher value means the planner can stop closer to the goal. In the yaw sweep, turning the block should change d much less than moving it a few cm.
2. **Arm vs block.** d for a 5 cm gripper move (set C) divided by d for a 5 cm block move (set A). Much larger than 1 (say > 3) means the arm dominates the cost: keep the goal-image arm pose consistent, or down-weight arm patches.
3. **Linear probe.** Ridge regression from flattened patch features to block (x, y), RMSE in cm on the test split. Also probe the tip position. Target: block RMSE ≤ 1 cm.
4. **Compute.** Encoder time per image, and token count, which drives predictor and planning time.

**1.4 Decision.** Keep the combinations that pass the three checks: monotonic, not flattening within 10 cm, and probe RMSE ≤ 1 cm. Among those, pick the one with the fewest tokens and the smallest encoder. If none passes, enlarge the object or tighten the crop and rerun. A higher input resolution is the last resort, because the token count grows quadratically.

Output: comparison table, cost-curve plots, and the chosen setting added to Step 0.

## Step 2: Training data

Save at every step:

- image o_t, before the action;
- the executed action a_t, after clipping to the workspace;
- measured tip position and commanded target;
- arm joint angles;
- block pose (x, y, yaw), for evaluation only.

Save one extra final frame o_T.

- Exploration policy:
  - ~70 % scripted pushes: go behind the block (around it if it is in the way) and push through it in a random direction. Use a random contact offset so the block also turns, and add noise to every action.
  - ~30 % smooth random walk, often without contact.
  - Random block pose and tip start per episode, up to 50 actions. Stop early if the block leaves the workspace.
- Don't teleport the block inside an episode: the model can't predict that transition. Moving the block by hand is tested in Step 4.
- Size: start with a 200-episode pilot, then 1000–2000 episodes (50–100k transitions). Rendering is the slow part (~50 ms per frame on a laptop, roughly an hour per 1000 episodes in one process), so use several worker processes.
- Checks:
  - 30–50 % of transitions move the block;
  - block positions cover the workspace evenly (heat map);
  - actions cover the full ±2.5 cm range;
  - IK error < 1 mm, tip height constant;
  - GIFs of random episodes look right, and ee_target[t+1] − ee_target[t] = a_t.
- Split by episode 90 / 5 / 5 with a fixed seed.
- Version 2 of the dataset adds domain randomization (lighting, table color, camera pose ±1 cm / ±1°) for the real robot. Keep version 1 clean for debugging.

## Step 3: Predictor training and comparison

**3.1 Feature cache.** Encode every frame once with the chosen encoder and pipeline, and store fp16 features per episode. Training only reads these. With ViT-S and 16×16 tokens: ~196 KB per frame, ~10 GB for 50k frames (~2.5 GB with 8×8 pooling).

**3.2 Baseline (DINO-WM)**

- Input: patch tokens of the last 3 frames. Each token is concatenated with an action embedding ((dx, dy) → linear → 10–16 dims) and a proprio embedding (commanded tip position).
- Model: 6-layer ViT with frame-causal attention that predicts the next frame's patch tokens; ~10–20M parameters.
- Loss: MSE to the true next-frame features (teacher forcing), plus a 2–3-step autoregressive rollout MSE.
- Training: AdamW, lr 1e-4 to 3e-4, warm-up + cosine, batch 32–64, bf16. Stop when validation loss flattens.

**3.3 Evaluation** (validation / test episodes)

1. **Multi-step error.** Feature MSE at 1, 3, 5 and 10 steps; it must clearly beat "copy the current frame". Report contact and non-contact transitions separately.
2. **Predicted block position.** Apply the Step 1 probe to the predicted features and report the error in cm after k steps. This is the easiest number to read.
3. **Action sensitivity.** From the same start frame, compare "push into the block" with "move away". The block should only move in the first case.
4. **Decoder (optional).** Features → image, with no gradient into the predictor, to show imagined rollouts next to the real frames.

**3.4 Ablations.** Change one thing at a time:

- 1 vs 3 history frames;
- 16×16 vs 8×8 tokens;
- with / without proprio;
- with / without rollout loss.

Drop the clearly worse ones and take 2–3 into Step 4.

## Step 4: Closed-loop planning in sim (final model choice)

**4.1 Goal images.** Block at the goal, arm at the parking point, rendered from `overhead`.

**4.2 Planner (CEM + MPC)**

- Cost: squared difference between the predicted final features and the goal features.
- Starting values: horizon 5 steps (1.5 s), 200 samples, 20 elites, 5 iterations, actions within ±2.5 cm. Execute the first action, then re-plan.
- Warm start from the previous mean, shifted by one step.
- If someone moves the block: every step, compare the last prediction with the new observation. If the error is far above normal (e.g. above the 99th percentile on training data), reset CEM to a wide distribution instead of warm-starting.
- Dry run before the world model exists: use the simulator itself as the model. Copy the state, simulate each candidate, and score it by block distance. Scoring by the encoder features of the rendered result is slower but tests the real cost. Either way, this tests the planner code, parameters and timing early.

**4.3 Evaluation**

- 50 random start/goal pairs where the block must move 5–25 cm; at most 60 steps each.
- Metrics: success rate (≤ 2 cm), final distance, steps used, planning time per step.
- Perturbation test: teleport the block by 5–15 cm at step 15. Does the robot recover and finish?
- Baselines:
  - random actions (lower bound);
  - a scripted pusher that uses the true state (upper bound);
  - the same model executed open-loop, to show what re-planning buys.

**4.4 Time budget.** At most 1–2 s per re-plan. If it is slower, use fewer samples or iterations, or 8×8 tokens.

**4.5 Final choice.** The highest success rate within the time budget. Make GIFs of the failures and sort them into two kinds:

- model errors: the predicted block position is wrong;
- planning errors: e.g. the gripper has to go around the block, which takes longer than the horizon. Try a longer horizon or intermediate goals.

## Step 5: Real robot

1. **Camera alignment.** Put the block at ~12 of the grid positions in the lab and photograph them with the real camera. Overlay the sim renders of the same positions and adjust the sim camera pose and FOV until the edges match.
2. **Visual gap.** Compute the feature distance between real and sim images of the same position, and convert it into an "equivalent block shift" with the Step 1 cost curves. If it is several cm, we need domain-randomized data or real fine-tuning.
3. **Real data.** 30–100 episodes through ROS 2 with exactly the same action definition (tip target (dx, dy), 0.3 s steps, fixed height). A simple red-color detector can give the block position for the scripted pushes. Same `.npz` format.
4. **Fine-tuning.** Keep the encoder frozen and fine-tune the predictor on real + sim data, sampled 1:1. Compare multi-step error and block-position error on real test episodes before and after.
5. **Closed-loop tests.** Goal photo: block at the goal, arm at the parking point, taken with the real camera. Run 10–20 trials, including someone moving the block mid-run. Low speed, workspace limits, one person on the emergency stop. Record video.

## Work packages

Five tracks, one person each; owners to be decided. Track 1 finishes first, and its owner can then help Track 3 (ablations) or Track 5 (lab work).

- **T1 Encoder study:** W1, W2
- **T2 Sim data:** W3, W4
- **T3 World model:** W5, W6
- **T4 Planner and sim evaluation:** W7, W9
- **T5 Real robot:** W8, W10, W11
- **Everyone:** W0, W12

| ID | Work | Step | Needs | Output | Track | Owner |
|---|---|---|---|---|---|---|
| W0 | Agree on the conventions and write them into the README | 0 | – | Conventions | all | |
| W1 | Render test sets A, B, C | 1.1 | W0 | Test images | T1 | |
| W2 | Encoder evaluation and decision | 1.2–1.4 | W1 | Table, plots, chosen encoder + pipeline | T1 | |
| W3 | Data collector + 200-episode pilot | 2 | W0 | Collector script, pilot data, checks | T2 | |
| W4 | Full dataset, then the domain-randomized version | 2 | W2, W3 (ideally W8) | Datasets | T2 | |
| W5 | Feature cache + training code, developed on the pilot data | 3.1–3.2 | W3 | Training pipeline | T3 | |
| W6 | Train, evaluate and compare predictors | 3.2–3.4 | W2, W4, W5 | 2–3 candidate models | T3 | |
| W7 | Planner, goal images, evaluation scripts; dry run with the simulator as the model | 4.1–4.2 | W0 | Planner + evaluation protocol | T4 | |
| W8 | ROS 2 driver with the same action interface, safety limits, camera alignment | 5.1 | W0 | Working real interface, aligned sim camera | T5 | |
| W9 | Sim evaluation and final model choice | 4.3–4.5 | W6, W7 | Results table, chosen model | T4 | |
| W10 | Real data, visual-gap check, fine-tuning | 5.2–5.4 | W8 (data), W6 (fine-tuning) | Fine-tuned model | T5 | |
| W11 | Real closed-loop tests and videos | 5.5 | W9, W10 | Real results, videos | T5 | |
| W12 | Report and presentation | – | all | Report, slides | all | |

## What can run in parallel

The steps are not strictly one after another. After W0 there are three phases with two sync points.

```mermaid
flowchart LR
  W0[W0 conventions] --> W1[W1 test renders] --> W2[W2 encoder choice]
  W0 --> W3[W3 collector + pilot]
  W0 --> W7[W7 planner + sim dry run]
  W0 --> W8[W8 robot interface + camera alignment]
  W3 --> W5[W5 training code]
  W2 --> W4[W4 full dataset]
  W3 --> W4
  W8 -.-> W4
  W2 --> W6[W6 train + compare]
  W4 --> W6
  W5 --> W6
  W6 --> W9[W9 sim evaluation + model choice]
  W7 --> W9
  W6 --> W10[W10 real data + fine-tuning]
  W8 --> W10
  W9 --> W11[W11 real tests]
  W10 --> W11
```

- **Phase 1, right after W0: one track each, in parallel.**
  - T1 renders test sets (W1) and evaluates encoders (W2). W2 can start on the existing 48 grid images while W1 renders the full sets.
  - T2 builds the collector and pilot dataset (W3).
  - T3 writes the training code (W5). It can start on fake tensors before the pilot data exists.
  - T4 builds the planner (W7).
  - T5 sets up the robot interface and aligns the camera (W8).
- **Sync point 1.** The encoder and image pipeline are fixed (W2) and, if the lab is available, the sim camera is aligned (W8). Then W4 collects the full dataset. If the camera changes later, the dataset is re-collected; that is automated and takes about an hour per 1000 episodes.
- **Phase 2.**
  - W6 trains on the full data.
  - W7 plugs in the models, and W9 picks the final one.
  - Meanwhile T5 collects real data with the final interface (first half of W10).
- **Sync point 2.** The final model is chosen (W9).
- **Phase 3.** Fine-tuning (W10), then real closed-loop tests (W11). W12 runs throughout, mostly at the end.

Strict order:

- W0 before everything;
- W2 before the full dataset (W4);
- W4 before training the final models (W6);
- W6 and W7 before the model choice (W9);
- W9 and W10 before the real tests (W11).
