"""Benchmark CEM + MLP World Model on random start/goal pairs in MuJoCo.

Compares 4 controllers on the same random tasks (max 60 steps):
    1. Random actions (lower bound)
    2. CEM Open-Loop (replan every H steps without feedback)
    3. CEM + MPC Closed-Loop (replan every step)
    4. CEM + MPC Closed-Loop with mid-run perturbation (teleport block at step 15)

Task suites:
    standard  6-24 cm shifts in any direction
    hard      18-30 cm shifts back toward the robot: the gripper starts on the near side of
              the block, so it has to travel around it first, and the push is longer than one
              10-step planning horizon

Usage:
    python scripts/eval/eval_cem.py
    python scripts/eval/eval_cem.py --trials 20
    python scripts/eval/eval_cem.py --suite hard --trials 50 --tol 0.01
    python scripts/eval/eval_cem.py --suite hard --trials 50 --ee-shaping 0
    python scripts/eval/eval_cem.py --suite hard --trials 50 --ee-shaping 0 --samples 256 --elites 24 --iters 3
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from models.device import get_device
from models.mlp_wm import MLPWorldModel
from planning.cem import CEMPlanner, make_position_push_cost
from sim.config import (
    ACTION_DT,
    BLOCK_INIT_X,
    BLOCK_INIT_Y,
    MAX_STEP,
    MOVE_FRAC,
    RENDERS_DIR,
    TIP_Z,
    X_RANGE,
    Y_RANGE,
)
from sim.robot import block_yaw, get_state_6d, load_model, move_joints_smooth, set_block_pose, solve_ik


def sample_tasks(n_trials, seed=100, suite="standard"):
    rng = np.random.default_rng(seed=seed)
    tasks = []
    for _ in range(n_trials):
        if suite == "hard":
            while True:
                bx, gx = rng.uniform(*BLOCK_INIT_X, size=2)
                by, gy = rng.uniform(*BLOCK_INIT_Y, size=2)
                d = np.hypot(gx - bx, gy - by)
                if 0.18 <= d <= 0.30 and gx - bx <= -0.06:
                    break
            byaw = rng.uniform(0.0, 2.0 * np.pi)
        else:
            bx = rng.uniform(*BLOCK_INIT_X)
            by = rng.uniform(*BLOCK_INIT_Y)
            byaw = rng.uniform(0.0, 2.0 * np.pi)
            for _ in range(100):
                gx = rng.uniform(*BLOCK_INIT_X)
                gy = rng.uniform(*BLOCK_INIT_Y)
                d = np.hypot(gx - bx, gy - by)
                if 0.06 <= d <= 0.24:
                    break
        # Pre-sample a deterministic perturbation target for fair comparison
        px = rng.uniform(*BLOCK_INIT_X)
        py = rng.uniform(*BLOCK_INIT_Y)
        tasks.append(((bx, by, byaw), np.array([gx, gy], dtype=np.float32), np.array([px, py], dtype=np.float32)))
    return tasks


def start_task(model, task):
    """Place the block and lower the gripper to its start point -> (data, gripper target xyz, joint config)."""
    (bx, by, byaw), _, _ = task
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    data.ctrl[7] = 0
    set_block_pose(model, data, bx, by, byaw)
    mujoco.mj_forward(model, data)

    # Lower gripper smoothly near a fixed safe start point
    target = np.array([0.45, 0.0, TIP_Z], dtype=float)
    if np.linalg.norm(target[:2] - np.array([bx, by])) < 0.07:
        target[:2] = np.clip([bx - 0.08, by], [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])
    q = solve_ik(model, data, np.array([target[0], target[1], 0.15]), data.qpos[:7].copy())
    move_joints_smooth(model, data, q, 0.6, 0.7)
    q = solve_ik(model, data, target, q)
    move_joints_smooth(model, data, q, 0.6, 0.7)
    return data, target, q


def run_trial(model, wm, planner, task, mode="mpc", max_steps=60, perturb_step=None, seed=0, tol=0.020, ee_shaping=0.15):
    _, goal_xy, perturb_xy = task
    rng = np.random.default_rng(seed=seed)
    data, target, q = start_task(model, task)

    planner.reset()
    cost_fn = make_position_push_cost(goal_xy, ee_shaping=ee_shaping)
    device = planner.device

    block_traj = [data.body("red_block").xpos[:2].copy()]
    plan_times = []
    prev_pred_block = None
    open_loop_queue = []

    for step in range(max_steps):
        if perturb_step is not None and step == perturb_step:
            set_block_pose(model, data, float(perturb_xy[0]), float(perturb_xy[1]), block_yaw(model, data))
            mujoco.mj_forward(model, data)

        state_np = get_state_6d(model, data)
        block_xy = state_np[2:4]
        dist = float(np.linalg.norm(block_xy - goal_xy))
        if dist <= tol:
            return True, dist, step, plan_times, np.asarray(block_traj)

        if prev_pred_block is not None and np.linalg.norm(block_xy - prev_pred_block) > 0.025:
            planner.reset()

        if mode == "random":
            action_np = rng.uniform(-MAX_STEP, MAX_STEP, size=2)
        elif mode == "open_loop":
            if not open_loop_queue:
                t0 = time.perf_counter()
                s0_t = torch.from_numpy(state_np).to(device)
                best_actions, _ = planner.plan(s0_t, wm.rollout, cost_fn, warm_start=False)
                plan_times.append(1000.0 * (time.perf_counter() - t0))
                open_loop_queue = list(best_actions.cpu().numpy())
            action_np = open_loop_queue.pop(0)
        else:  # mpc
            t0 = time.perf_counter()
            s0_t = torch.from_numpy(state_np).to(device)
            best_actions, _ = planner.plan(s0_t, wm.rollout, cost_fn, warm_start=True)
            plan_times.append(1000.0 * (time.perf_counter() - t0))
            action_np = best_actions[0].cpu().numpy()
            with torch.no_grad():
                prev_pred_block = wm.predict_next(s0_t, best_actions[0]).cpu().numpy()[2:4]

        target[:2] = np.clip(target[:2] + action_np, [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])
        q = solve_ik(model, data, target, q)
        move_joints_smooth(model, data, q, ACTION_DT, MOVE_FRAC)
        block_traj.append(data.body("red_block").xpos[:2].copy())

    final_dist = float(np.linalg.norm(data.body("red_block").xpos[:2] - goal_xy))
    return final_dist <= tol, final_dist, max_steps, plan_times, np.asarray(block_traj)


def plot_summary(results, sample_trajs, out_path, tol=0.020, suite="standard"):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    names = list(results.keys())
    rates = [100.0 * results[k]["success_rate"] for k in names]
    colors = ["#7f7f7f", "#ff7f0e", "#2ca02c", "#1f77b4"]
    bars = axes[0].bar(names, rates, color=colors)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel(f"Success rate (<= {100 * tol:g} cm) [%]")
    axes[0].set_title(f"CEM + MLP World Model Benchmark ({suite})")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].tick_params(axis="x", rotation=12)
    for bar, r in zip(bars, rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2, r + 2, f"{r:.0f}%", ha="center", fontweight="bold")

    # Right panel: 6 example closed-loop MPC trajectories
    ax = axes[1]
    for idx, (traj, goal_xy, ok) in enumerate(sample_trajs[:6]):
        color = "#2ca02c" if ok else "#d62728"
        ax.plot(traj[:, 0], traj[:, 1], "-", color=color, alpha=0.8, linewidth=1.8)
        ax.scatter([traj[0, 0]], [traj[0, 1]], color="black", s=25, zorder=4)
        ax.scatter([goal_xy[0]], [goal_xy[1]], color=color, marker="*", s=110, zorder=5)
    ax.set_xlim(X_RANGE[0] - 0.02, X_RANGE[1] + 0.02)
    ax.set_ylim(Y_RANGE[0] - 0.02, Y_RANGE[1] + 0.02)
    ax.set_aspect("equal")
    ax.set_title("Sample MPC Trajectories (dot=start, star=goal)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Benchmark CEM planner on MLP World Model.")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "mlp_pos5000_e100.pt")
    parser.add_argument("--trials", type=int, default=30, help="number of random start/goal tasks")
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--suite", choices=["standard", "hard"], default="standard")
    parser.add_argument("--tol", type=float, default=0.020, help="success distance to the goal (m)")
    parser.add_argument(
        "--ee-shaping", type=float, default=0.15,
        help="weight of the cost term that pulls the gripper behind the block; 0 = block-only cost",
    )
    parser.add_argument("--samples", type=int, default=512, help="CEM samples per iteration")
    parser.add_argument("--elites", type=int, default=32)
    parser.add_argument("--iters", type=int, default=5, help="CEM iterations per planning step")
    parser.add_argument("--plot", type=Path, default=None, help="default: renders/cem_eval[_hard].png")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    device = get_device(args.device)
    wm, _ = MLPWorldModel.load_checkpoint(args.ckpt, device=device)
    model = load_model()
    planner = CEMPlanner(horizon=10, num_samples=args.samples, num_elites=args.elites, num_iters=args.iters, device=device)
    tasks = sample_tasks(args.trials, seed=100, suite=args.suite)
    if args.plot is None:
        args.plot = RENDERS_DIR / ("cem_eval.png" if args.suite == "standard" else f"cem_eval_{args.suite}.png")

    configs = [
        ("Random", "random", None),
        ("Open-Loop CEM", "open_loop", None),
        ("MPC CEM", "mpc", None),
        ("MPC + Perturb", "mpc", 15),
    ]

    print(
        f"=== CEM Benchmark ({args.suite}: {args.trials} tasks, success <= {100 * args.tol:g} cm, "
        f"max {args.max_steps} steps, device={device}) ===\n"
    )
    print(f"{'Controller':<16s} | {'Success':>8s} | {'Final dist':>11s} | {'Mean steps':>10s} | {'Plan time':>10s}")
    print("-" * 68)

    results = {}
    mpc_samples = []

    for label, mode, p_step in configs:
        successes, dists, steps_list, all_times = [], [], [], []
        for i, task in enumerate(tasks):
            ok, dist, steps, p_times, traj = run_trial(
                model, wm, planner, task, mode=mode, max_steps=args.max_steps, perturb_step=p_step, seed=i,
                tol=args.tol, ee_shaping=args.ee_shaping,
            )
            successes.append(ok)
            dists.append(dist)
            steps_list.append(steps)
            all_times.extend(p_times)
            if label == "MPC CEM":
                mpc_samples.append((traj, task[1], ok))

        res = {
            "success_rate": float(np.mean(successes)),
            "mean_dist_cm": 100.0 * float(np.mean(dists)),
            "mean_steps": float(np.mean(steps_list)),
            "mean_plan_ms": float(np.mean(all_times)) if all_times else 0.0,
        }
        results[label] = res
        print(
            f"{label:<16s} | {100 * res['success_rate']:6.1f}%  | "
            f"{res['mean_dist_cm']:8.2f} cm | {res['mean_steps']:10.1f} | "
            f"{res['mean_plan_ms']:7.1f} ms"
        )

    plot_summary(results, mpc_samples, args.plot, tol=args.tol, suite=args.suite)
    print(f"\nSaved benchmark plot: {args.plot}")


if __name__ == "__main__":
    main()
