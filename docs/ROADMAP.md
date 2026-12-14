# Simulation roadmap

![Roadmap](roadmap.png)

Each colored block is a milestone, and the pills hanging off it are the small steps that lead to it. We take those one at a time, in order.

The first half of the path uses a small world model that works on positions instead of images. We collect states and actions from the simulator, train an MLP to predict the next state and plan with it using CEM. That way the whole loop of data, model and planner runs on something small enough to debug. The second half moves to camera images: an image dataset, DINO-WM on top of a frozen encoder, and the same planner steering the arm toward a goal image.

The dashed hexagons in the middle are side tasks anyone can pick up at any time. Each arrow points to the milestone that needs it. The encoder test and the DINO-WM codebase feed DINO-WM. The planner dry run tests the CEM planner early by using MuJoCo itself as the model. The eval and video tools are for visual MPC and the final report.


## Progress

### Main path
- [x] **Sim setup** — MuJoCo scene (`assets/franka_table.xml`), IK + gravity compensation (`sim/robot.py`)
- [x] **Position dataset** — Mixed pushing policy (`sim/policy.py`), collector and validator (`scripts/data/`); validated on 1,000 episodes (~30k transitions, 43.2% contact, 100% workspace coverage, 1.63 mm mean tip error)
- [x] **Small world model** — Residual MLP on 6D positions (`models/mlp_wm.py`, `scripts/train/train_mlp.py`, `scripts/eval/eval_mlp.py`); evaluated on 75 held-out test episodes (1.82 mm 1-step contact error, 0.40 cm 5-step rollout, 0.85 cm 10-step rollout)
- [x] **CEM planner** — Vectorized CEM + receding-horizon MPC (`planning/cem.py`, `scripts/demos/run_mpc.py`, `scripts/eval/eval_cem.py`); 100% success on 30 random tasks (1.06 cm mean final dist, 15.7 steps, 66.5 ms/step) and 100% recovery under mid-run perturbations
- [ ] **Image dataset** — Cropped overhead frames
- [ ] **DINO-WM** — Frozen encoder + latent predictor
- [ ] **Visual MPC** — Closed-loop control toward a goal image + human perturbation
- [ ] **Demo and report** — GIFs, MLP vs. DINO-WM comparison, slides

### Side tasks
- [x] **Planner dry run** — Covered directly by validating `CEMPlanner` on the position MLP
- [ ] **DINO-WM codebase** — Data format and training setup
- [x] **Encoder test** — `dinov2_vits14` + workspace crop (`280×280 → 224×224`) + `8×8` pooling (64 tokens) via `scripts/eval/encoder_test.py` (`Spear=0.992`, `d10/d5=2.24`, `EERMSE=0.94 cm`, `GoalRMS=3.48 cm`, `BlkRMSE=3.72 cm` on 2k images with green goal disk and arm occlusions)
- [ ] **Eval and video tools** — Metrics and GIFs
