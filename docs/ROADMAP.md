# Simulation roadmap

![Roadmap](roadmap.png)

Each colored block is a milestone, and the pills hanging off it are the small steps that lead to it. We take those one at a time, in order.

The first half of the path uses a small world model that works on positions instead of images. We collect states and actions from the simulator, train an MLP to predict the next state and plan with it using CEM. That way the whole loop of data, model and planner runs on something small enough to debug. The second half moves to camera images: an image dataset, DINO-WM on top of a frozen encoder, and the same planner steering the arm toward a goal image.

The dashed hexagons in the middle are side tasks anyone can pick up at any time. Each arrow points to the milestone that needs it. The encoder test and the DINO-WM codebase feed DINO-WM. The planner dry run tests the CEM planner early by using MuJoCo itself as the model. The eval and video tools are for visual MPC and the final report.


## Progress

### Main path
- [x] **Sim setup** — MuJoCo scene (`assets/franka_table.xml`), IK solver, and smooth control (`sim/robot.py`)
- [x] **Position dataset** — Mixed pushing policy (`sim/policy.py`), collector and validator (`scripts/data/`); validated on 1,000 episodes (30,217 transitions, 43.2% contact, 100% workspace coverage, 1.63 mm mean tip error)
- [x] **Small world model** — Residual MLP on 6D positions (`models/mlp_wm.py`, `scripts/train/train_mlp.py`, `scripts/eval/eval_mlp.py`); frozen baseline trained on 5,000 episodes for 100 epochs (best epoch 96). On 375 test episodes: 1.44 mm 1-step contact error, 0.26 cm 5-step rollout, 0.52 cm 10-step rollout
- [x] **CEM planner** — Vectorized CEM + receding-horizon MPC (`planning/cem.py`, `scripts/demos/run_mpc.py`, `scripts/eval/eval_cem.py`). With the gripper-shaping cost, MPC succeeds on 100% of the standard tasks (30 tasks, 6–24 cm, 0.91 cm final distance) and of the hard tasks (50 tasks, 18–30 cm back toward the robot), even at a 1 cm threshold and with perturbations. With a block-only cost, closer to what visual MPC gets, MPC drops to 57% on standard and 60% on hard tasks (32% with a perturbation); this hard, block-only setting is the benchmark for comparing the MLP with DINO-WM
- [x] **Image dataset** — Cropped front-camera frames (`scripts/data/collect_images.py`, `scripts/data/check_images.py`); 1,000 episodes, 31,217 frames (0.50 GB), same trajectories as the position dataset, block visible in 97.6% of frames (median 96% of its pixels)
- [ ] **DINO-WM** — Frozen encoder + latent predictor
- [ ] **Visual MPC** — Closed-loop control toward a goal image + human perturbation
- [ ] **Demo and report** — GIFs, MLP vs. DINO-WM comparison, slides

### Side tasks
- [x] **Planner dry run** — Covered by validating `CEMPlanner` directly on the position MLP
- [ ] **DINO-WM codebase** — Data format and training setup
- [x] **Encoder test** — `dinov2_vits14` + front-camera crop (`230×230 → 224×224`) + `8×8` grid (`scripts/eval/encoder_test.py`): `Spear=0.986`, `d10/d5=2.17`, `EERMSE=0.42 cm`, `GoalRMS=2.41 cm`, `BlkRMSE=2.21 cm` (1.83 cm with the block at least half visible, 1.31 cm median) on 2k images. On all 31k real pushing frames, split by episode, the block probe reaches 1.02 cm RMSE (0.71 cm median; 0.88 / 0.56 cm at `16×16`). A red-pixel reader gets 0.27 cm median on frames where the block is visible, so the images themselves hold sub-centimeter position
- [ ] **Eval and video tools** — Metrics and GIFs
