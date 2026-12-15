"""Interactive closed-loop MPC demo using the trained MLP World Model + CEM planner.

Shows a green goal circle on the table. While running in the MuJoCo viewer, you can
perturb the red block with the mouse (double-click the red block, then Ctrl + right-drag)
and watch the robot detect the disturbance and replan automatically!

Usage:
    python scripts/demos/run_mpc.py
    python scripts/demos/run_mpc.py --seed 3 --goal 0.62 0.12
    python scripts/demos/run_mpc.py --perturb-step 15
    python scripts/demos/run_mpc.py --headless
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
from models.mlp_wm import MLPWorldModel
from planning.cem import CEMPlanner, make_position_push_cost
from sim.config import ACTION_DT, BLOCK_INIT_X, BLOCK_INIT_Y, MOVE_FRAC, TIP_Z, X_RANGE, Y_RANGE
from sim.robot import (
    block_yaw,
    get_goal_marker_xy,
    get_state_6d,
    load_model,
    move_joints_smooth,
    set_block_pose,
    set_goal_marker,
    set_workspace_bounds_visible,
    solve_ik,
)


def main():
    parser = argparse.ArgumentParser(description="Interactive CEM + MLP World Model MPC demo.")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "mlp_pos5000_e100.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--goal", type=float, nargs=2, default=None, metavar=("GX", "GY"))
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--perturb-step", type=int, default=None, help="teleport block at this step")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    device = get_device(args.device)
    wm, _ = MLPWorldModel.load_checkpoint(args.ckpt, device=device)
    planner = CEMPlanner(
        horizon=args.horizon,
        num_samples=args.samples,
        num_elites=32,
        num_iters=5,
        device=device,
    )

    rng = np.random.default_rng(seed=args.seed)
    model = load_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    data.ctrl[7] = 0  # close gripper

    # Sample start block pose and goal (at least 10 cm apart)
    bx = rng.uniform(*BLOCK_INIT_X)
    by = rng.uniform(*BLOCK_INIT_Y)
    byaw = rng.uniform(0.0, 2.0 * np.pi)
    set_block_pose(model, data, bx, by, byaw)

    if args.goal is not None:
        goal_xy = np.array(args.goal, dtype=np.float32)
    else:
        for _ in range(50):
            cand = np.array([rng.uniform(0.42, 0.68), rng.uniform(-0.15, 0.15)], dtype=np.float32)
            if 0.10 <= np.linalg.norm(cand - np.array([bx, by])) <= 0.24:
                goal_xy = cand
                break
        else:
            goal_xy = np.array([0.55, 0.0], dtype=np.float32)

    set_goal_marker(model, data, goal_xy, visible=True)
    set_workspace_bounds_visible(model, visible=True)
    mujoco.mj_forward(model, data)

    cost_fn = make_position_push_cost(goal_xy)
    viewer = None if args.headless else mujoco.viewer.launch_passive(model, data)
    step_counter = [0]

    print(f"Device: {device} | Start block: ({bx:.3f}, {by:.3f}) | Goal: ({goal_xy[0]:.3f}, {goal_xy[1]:.3f})")
    if viewer is not None:
        print("TIP: Double-click the red block or green disk and Ctrl + right-drag to move them live!")

    try:
        # Lower gripper smoothly to a safe start position at pushing height
        target = np.array([0.45, 0.0, TIP_Z], dtype=float)
        if np.linalg.norm(target[:2] - np.array([bx, by])) < 0.07:
            target[:2] = np.clip(np.array([bx - 0.08, by]), [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])

        q = solve_ik(model, data, np.array([target[0], target[1], 0.15]), data.qpos[:7].copy())
        if not move_joints_smooth(model, data, q, 0.8, 0.7, viewer, step_counter):
            return
        q = solve_ik(model, data, target, q)
        if not move_joints_smooth(model, data, q, 0.8, 0.7, viewer, step_counter):
            return

        prev_pred_block = None
        plan_times_ms = []
        reached = False
        step = 0

        while True:
            if args.headless and step >= args.max_steps:
                break
            if viewer is not None and not viewer.is_running():
                break

            state_np = get_state_6d(model, data)
            block_xy = state_np[2:4]

            live_goal = get_goal_marker_xy(model, data, clamp_to_table=True)
            if np.linalg.norm(live_goal - goal_xy) > 0.005:
                goal_xy = live_goal
                cost_fn = make_position_push_cost(goal_xy)
                planner.reset()
                reached = False
                print(f"  [!] Goal marker moved to ({goal_xy[0]:.3f}, {goal_xy[1]:.3f}) -> replanning!")

            dist = float(np.linalg.norm(block_xy - goal_xy))

            # Optional scripted perturbation
            if args.perturb_step is not None and step == args.perturb_step:
                angle = rng.uniform(0.0, 2.0 * np.pi)
                new_b = block_xy + rng.uniform(0.07, 0.12) * np.array([np.cos(angle), np.sin(angle)])
                new_b[0] = np.clip(new_b[0], *BLOCK_INIT_X)
                new_b[1] = np.clip(new_b[1], *BLOCK_INIT_Y)
                set_block_pose(model, data, float(new_b[0]), float(new_b[1]), block_yaw(model, data))
                mujoco.mj_forward(model, data)
                print(f"\n>>> [SCRIPTED PERTURBATION at step {step}] Block moved to ({new_b[0]:.3f}, {new_b[1]:.3f}) <<<\n")
                state_np = get_state_6d(model, data)
                block_xy = state_np[2:4]
                dist = float(np.linalg.norm(block_xy - goal_xy))

            # Detect unexpected perturbation (scripted or mouse drag)
            if prev_pred_block is not None:
                surprise = float(np.linalg.norm(block_xy - prev_pred_block))
                if surprise > 0.025:
                    print(f"  [!] Perturbation detected ({100 * surprise:.1f} cm jump) -> resetting CEM")
                    planner.reset()
                    reached = False

            # Check goal condition with hysteresis (stay idle until block drifts > 3 cm)
            if reached and dist > 0.030:
                print(f"  [!] Block moved away from goal ({100 * dist:.1f} cm) -> replanning!")
                reached = False
                planner.reset()

            if dist <= 0.020 or reached:
                if not reached:
                    print(f"Step {step:2d}: GOAL REACHED! (dist={100 * dist:.2f} cm)")
                    reached = True
                    planner.reset()
                if args.headless:
                    break
                # Stay alive in interactive viewer waiting for the user to drag block or goal
                prev_pred_block = block_xy.copy()
                for _ in range(25):
                    mujoco.mj_step(model, data)
                    step_counter[0] += 1
                    if not viewer.is_running():
                        return
                    if step_counter[0] % 8 == 0:
                        viewer.sync()
                        time.sleep(8 * model.opt.timestep)
                    if np.linalg.norm(get_goal_marker_xy(model, data, clamp_to_table=True) - goal_xy) > 0.005:
                        break
                continue

            # Plan next action sequence with CEM
            t0 = time.perf_counter()
            s0_t = torch.from_numpy(state_np).to(device)
            best_actions, best_cost = planner.plan(s0_t, wm.rollout, cost_fn, warm_start=True)
            plan_ms = 1000.0 * (time.perf_counter() - t0)
            plan_times_ms.append(plan_ms)

            action_np = best_actions[0].cpu().numpy()
            with torch.no_grad():
                pred_next = wm.predict_next(s0_t, best_actions[0]).cpu().numpy()
            prev_pred_block = pred_next[2:4].copy()

            # Execute ONLY the first action in MuJoCo (receding horizon)
            target[:2] = np.clip(
                target[:2] + action_np,
                [X_RANGE[0], Y_RANGE[0]],
                [X_RANGE[1], Y_RANGE[1]],
            )
            q = solve_ik(model, data, target, q)
            if not move_joints_smooth(model, data, q, ACTION_DT, MOVE_FRAC, viewer, step_counter):
                return

            step += 1
            if step % 5 == 0 or step == 1:
                new_dist = float(np.linalg.norm(data.body("red_block").xpos[:2] - goal_xy))
                print(
                    f"Step {step:2d}: dist={100 * new_dist:5.2f} cm | "
                    f"action=({action_np[0]:+.3f}, {action_np[1]:+.3f}) | "
                    f"plan={plan_ms:4.1f} ms"
                )

        final_dist = float(np.linalg.norm(data.body("red_block").xpos[:2] - goal_xy))
        mean_ms = float(np.mean(plan_times_ms)) if plan_times_ms else 0.0
        print(
            f"\nFinished in {step} steps | final dist={100 * final_dist:.2f} cm "
            f"| success={final_dist <= 0.020} | mean plan time={mean_ms:.1f} ms/step"
        )
    finally:
        if viewer is not None and viewer.is_running():
            viewer.close()


if __name__ == "__main__":
    main()
