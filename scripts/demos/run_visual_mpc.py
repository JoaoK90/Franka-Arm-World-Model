"""Visual MPC demo: DINO-WM + CEM pushes the block to a goal *image*, from front-camera frames only.

In the viewer the green disk marks the goal. It is drawn on screen only, so the robot's camera
never sees it. Perturb the block with the mouse (double-click it, then Ctrl + right-drag): the
probe reads a block position that no longer matches the model's prediction, and the controller
replans. A GIF of the run (front camera | goal image) is saved at the end.

Usage (on macOS the viewer needs `mjpython` instead of `python`):
    mjpython scripts/demos/run_visual_mpc.py --task 2
    python scripts/demos/run_visual_mpc.py --headless --suite hard --task 3 --perturb-step 15
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import mujoco.viewer
import numpy as np
import torch

from models.device import get_device
from models.dino_encoder import DinoEncoder
from models.dino_wm import TokenPredictor
from models.probe import load_probe
from planning.cem import CEMPlanner
from planning.mpc import POSITION_SURPRISE_M, MPCAgent, run_trial
from planning.visual_mpc import (
    GOAL_ARM_POSES,
    VISUAL_COSTS,
    TokenWorldModel,
    VisualObserver,
    goal_token_weights,
    make_visual_cost,
    probe_block_surprise,
    read_goal_from_pixels,
    render_goal_image,
)
from sim.camera import CameraRig
from sim.config import RENDERS_DIR, VISION_CAMERA, VISION_CROP
from sim.env import TASK_SUITES, PushEnv, sample_tasks
from sim.robot import draw_goal_in_viewer, draw_workspace_in_viewer, load_model
from sim.utils import save_gif, side_by_side


def main():
    parser = argparse.ArgumentParser(description="Visual MPC demo (DINO-WM + CEM, camera only).")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "dino_wm_final.pt")
    parser.add_argument("--probe", type=Path, default=ROOT / "checkpoints" / "token_probe_final.pt")
    parser.add_argument("--cost", choices=VISUAL_COSTS, default="contact")
    parser.add_argument("--goal-arm", choices=GOAL_ARM_POSES, default="behind", help="arm pose in the goal image")
    parser.add_argument("--ee-shaping", type=float, default=0.15)
    parser.add_argument("--goal-from", choices=("image", "pixels", "true"), default="pixels",
                        help="goal position read by the probe or the red-pixel detector, or the exact one")
    parser.add_argument("--gripper-from", choices=("probe", "kinematics"), default="kinematics",
                        help="gripper positions read by the probe, or from kinematics")
    parser.add_argument("--suite", choices=TASK_SUITES, default="standard")
    parser.add_argument("--task", type=int, default=0, help="task index in the benchmark task set")
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--perturb-step", type=int, default=None, help="teleport the block at this step")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--once", action="store_true",
                        help="stop after solving once instead of staying open to react to block drags")
    parser.add_argument("--gif", type=Path, default=RENDERS_DIR / "visual_mpc_demo.gif")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()
    if not args.probe.exists():
        parser.error(f"no token probe at {args.probe}: train one with python scripts/train/train_probe.py")

    device = get_device(args.device)
    predictor, meta = TokenPredictor.load_checkpoint(args.ckpt, device=device)
    probe, _ = load_probe(args.probe, device=device)
    encoder = DinoEncoder(meta.get("encoder", "dinov2_vits14"), pool_grid=meta.get("grid", 8), device=device)
    model = load_model()
    env = PushEnv(model)
    rig = CameraRig(model, cameras={VISION_CAMERA: VISION_CROP})
    wm = TokenWorldModel(predictor)
    observer = VisualObserver(rig, encoder, wm)
    planner = CEMPlanner(horizon=args.horizon, num_samples=args.samples, num_elites=min(32, args.samples),
                         num_iters=args.iters, device=device)
    agent = MPCAgent(planner, wm, surprise_fn=probe_block_surprise(probe, wm), surprise_threshold=POSITION_SURPRISE_M)

    task = sample_tasks(args.task + 1, seed=100, suite=args.suite)[args.task]
    env.reset(task)  # the goal image shows the start scene with the block moved to the goal
    goal_image = render_goal_image(model, env.data, rig, task, env.q, args.goal_arm)
    weights = goal_token_weights(model, env.data, rig, observer, task, env.q) if args.cost == "weighted" else None
    goal_xy = task.goal_xy if args.goal_from == "true" else None
    if args.goal_from == "pixels":
        goal_xy, _ = read_goal_from_pixels(model, env.data, rig, task, env.q)
    cost_fn, goal_read = make_visual_cost(args.cost, observer.encode(goal_image), probe, predictor, goal_xy=goal_xy,
                                          ee_shaping=args.ee_shaping, token_weights=weights,
                                          gripper_source=(lambda: wm.gripper_xy) if args.gripper_from == "kinematics" else None)
    print(f"Task {args.task} ({args.suite}): block {np.round(task.block_pose[:2], 3)} -> goal "
          f"{task.goal_xy.round(3)} | cost={args.cost}, goal arm={args.goal_arm} | device={device}")
    if goal_read is not None:
        print(f"Goal position used by the cost ({args.goal_from}): {goal_read.round(3)}")

    viewer = None
    if not args.headless:
        viewer = mujoco.viewer.launch_passive(model, env.data)
        env.viewer = viewer
        draw_goal_in_viewer(viewer, model, task.goal_xy)  # on screen only: the camera never sees it
        draw_workspace_in_viewer(viewer, model)
        print("TIP: double-click the red block, then Ctrl + right-drag to move it while the robot works.")

    def log(step, dist, agent):
        if step % 5 == 0:
            plan_ms = agent.plan_times_ms[-1] if agent.plan_times_ms else 0.0
            print(f"  step {step:2d}: block {100 * dist:5.1f} cm from goal | plan {plan_ms:4.0f} ms "
                  f"| perturbations detected: {agent.n_perturbations}")

    frames = []
    gif_saved = False
    wake_dist = max(0.035, 1.4 * POSITION_SURPRISE_M)
    try:
        if args.headless or args.once:
            result = run_trial(env, agent, observer, task, cost_fn, max_steps=args.max_steps,
                               perturb_step=args.perturb_step, seed=args.task, log=log,
                               record=lambda e: side_by_side(rig.capture(e.data)[VISION_CAMERA], goal_image))
            print(f"\n{'SUCCESS' if result.success else 'FAILED'}: final distance {100 * result.final_dist:.2f} cm "
                  f"after {result.steps} steps ({result.n_perturbations} perturbation resets)")
            save_gif(args.gif, result.frames, fps=6)
            gif_saved = True
            print(f"Saved GIF (front camera | goal image): {args.gif}")

            if viewer is not None and viewer.is_running():
                print("Done. Close the window to exit.")
                while viewer.is_running():
                    mujoco.mj_step(model, env.data)
                    viewer.sync()
                    time.sleep(model.opt.timestep)
        else:
            torch.manual_seed(args.task)
            observer.reset()
            agent.reset(cost_fn, seed=args.task)
            max_gif_frames = 200
            frames.append(side_by_side(rig.capture(env.data)[VISION_CAMERA], goal_image))
            reached = False
            step = 0

            while viewer.is_running():
                if reached:
                    for _ in range(25):
                        mujoco.mj_step(model, env.data)
                        viewer.sync()
                        time.sleep(model.opt.timestep)
                        if not viewer.is_running():
                            break
                    if not viewer.is_running():
                        break
                    idle_img = rig.capture(env.data)[VISION_CAMERA]
                    if goal_read is not None:
                        with torch.no_grad():
                            z_idle = observer.encode(idle_img)[None]
                            probe_xy = probe.predict(predictor.denormalize(z_idle))[0, -2:].cpu().numpy()
                        probe_dist = float(np.linalg.norm(probe_xy - goal_read))
                    else:
                        probe_dist = float(np.linalg.norm(env.block_xy() - task.goal_xy))
                    if probe_dist > wake_dist:
                        print(f"\n  [!] Block moved away from goal ({100 * probe_dist:.1f} cm) -> replanning!")
                        reached = False
                        observer.reset()
                        agent.reset(cost_fn, seed=args.task)
                    continue

                if args.perturb_step is not None and step == args.perturb_step:
                    env.move_block(task.perturb_xy)
                    print(f"\n>>> [SCRIPTED PERTURBATION at step {step}] <<<\n")

                state = observer(env)
                dist = float(np.linalg.norm(env.block_xy().astype(np.float32) - task.goal_xy))
                log(step, dist, agent)
                if dist <= 0.020:
                    reached = True
                    agent.reset(cost_fn)
                    print(f"\nStep {step:2d}: GOAL REACHED! (dist={100 * dist:.2f} cm). "
                          "Drag the red block with the mouse to test recovery, or close the window to exit.")
                    if not gif_saved:
                        save_gif(args.gif, frames, fps=6)
                        gif_saved = True
                        print(f"Saved GIF (front camera | goal image): {args.gif}")
                    continue

                alive = env.step(agent.act(state))
                step += 1
                if not alive:
                    break
                if len(frames) < max_gif_frames:
                    frames.append(side_by_side(rig.capture(env.data)[VISION_CAMERA], goal_image))
    finally:
        if not gif_saved and frames:
            save_gif(args.gif, frames, fps=6)
            print(f"Saved GIF (front camera | goal image): {args.gif}")
        rig.close()
        if viewer is not None and viewer.is_running():
            viewer.close()


if __name__ == "__main__":
    main()
