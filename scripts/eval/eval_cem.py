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

Tasks and the control loop live in sim/env.py and planning/mpc.py. Torch is seeded per trial,
so a rerun on the same machine gives the same numbers.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.device import get_device
from models.mlp_wm import MLPWorldModel
from planning.cem import CEMPlanner, make_position_push_cost
from planning.mpc import (
    POSITION_SURPRISE_M,
    RESULTS_HEADER,
    MPCAgent,
    PositionObserver,
    RandomAgent,
    format_result_row,
    position_surprise,
    run_trial,
    summarize_trials,
)
from sim.config import RENDERS_DIR, X_RANGE, Y_RANGE, repo_path
from sim.env import TASK_SUITES, PushEnv, sample_tasks  # noqa: F401  (sample_tasks stays importable from here)
from sim.robot import load_model


def start_task(model, task):
    """Place the block and lower the gripper to its start point -> (data, gripper target xyz, joint config)."""
    env = PushEnv(model)
    env.reset(task)
    return env.data, env.target, env.q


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
    parser.add_argument("--suite", choices=TASK_SUITES, default="standard")
    parser.add_argument("--tol", type=float, default=0.020, help="success distance to the goal (m)")
    parser.add_argument(
        "--ee-shaping", type=float, default=0.15,
        help="weight of the cost term that pulls the gripper behind the block; 0 = block-only cost",
    )
    parser.add_argument("--samples", type=int, default=512, help="CEM samples per iteration")
    parser.add_argument("--elites", type=int, default=32)
    parser.add_argument("--iters", type=int, default=5, help="CEM iterations per planning step")
    parser.add_argument("--plot", type=Path, default=None, help="default: renders/cem_eval[_hard].png")
    parser.add_argument("--json", type=Path, default=None, help="also save summary + per-trial results here")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    device = get_device(args.device)
    wm, _ = MLPWorldModel.load_checkpoint(args.ckpt, device=device)
    env = PushEnv(load_model())
    planner = CEMPlanner(horizon=10, num_samples=args.samples, num_elites=args.elites, num_iters=args.iters,
                         device=device)
    observe = PositionObserver(device)
    tasks = sample_tasks(args.trials, seed=100, suite=args.suite)
    if args.plot is None:
        args.plot = RENDERS_DIR / ("cem_eval.png" if args.suite == "standard" else f"cem_eval_{args.suite}.png")

    mpc = MPCAgent(planner, wm, surprise_fn=position_surprise,
                   surprise_threshold=POSITION_SURPRISE_M)
    configs = [
        ("Random", RandomAgent(), None),
        ("Open-Loop CEM", MPCAgent(planner, wm, open_loop=True), None),
        ("MPC CEM", mpc, None),
        ("MPC + Perturb", mpc, 15),
    ]

    print(
        f"=== CEM Benchmark ({args.suite}: {args.trials} tasks, success <= {100 * args.tol:g} cm, "
        f"max {args.max_steps} steps, device={device}) ===\n"
    )
    print(RESULTS_HEADER)

    results, per_trial, mpc_samples = {}, {}, []
    for label, agent, perturb_step in configs:
        trials = [
            run_trial(env, agent, observe, task, make_position_push_cost(task.goal_xy, ee_shaping=args.ee_shaping),
                      max_steps=args.max_steps, perturb_step=perturb_step, tol=args.tol, seed=i)
            for i, task in enumerate(tasks)
        ]
        results[label] = summarize_trials(trials)
        per_trial[label] = [{"success": bool(r.success), "final_dist_cm": 100.0 * r.final_dist, "steps": r.steps}
                            for r in trials]
        if label == "MPC CEM":
            mpc_samples = [(r.block_traj, task.goal_xy, r.success) for r, task in zip(trials, tasks)]
        print(format_result_row(label, results[label]))

    plot_summary(results, mpc_samples, args.plot, tol=args.tol, suite=args.suite)
    print(f"\nSaved benchmark plot: {args.plot}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "suite": args.suite, "trials": args.trials, "max_steps": args.max_steps, "tol": args.tol,
            "ee_shaping": args.ee_shaping, "checkpoint": repo_path(args.ckpt), "results": results, "per_trial": per_trial,
        }, indent=2))
        print(f"Saved results JSON:   {args.json}")

if __name__ == "__main__":
    main()
