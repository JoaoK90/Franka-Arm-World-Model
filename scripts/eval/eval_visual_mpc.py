"""Visual MPC benchmark: CEM planning with the DINO-WM token predictor, from camera images only.

At every step the front camera frame is encoded by frozen DINOv2 (8x8 tokens). CEM samples action
plans, DINO-WM imagines the tokens of each plan's future frames, and a cost scores them against a goal
image: the same scene rendered with the block at the goal. The first action of the best plan is
executed, and planning starts again from the new frame. The planner never sees positions; they are
read from the simulator only to score success.

Cost (--cost):
    token    token distance to the goal image (pure DINO-WM)
    weighted the same distance, weighted toward the tokens where the block is and where it must go
             (the tokens that change when only the block moves); the others get --weight-floor
    probe    the MLP benchmark's position cost on (ee, block) positions that the token probe
             (scripts/train/train_probe.py) reads out of the imagined frames.
             --ee-shaping as in eval_cem.py: 0 = block-only cost. With --ee-shaping 0 --goal-from true it
             is a diagnostic that separates the world model's quality from the image cost's
    contact  probe + contact prior: imagined block motion only counts near the gripper, so the
             planner cannot exploit a model that moves the block without contact (default)

Goal position for the probe costs (--goal-from):
    image   read out of the goal image by the probe
    pixels  read out of goal images by the red-pixel detector and the known camera (no learned model);
            falls back to the probe when the block is hidden in every candidate image (default)
    true    the exact goal, as the MLP gets

Gripper positions for the probe costs (--gripper-from):
    probe       read out of the imagined frames by the probe
    kinematics  the commanded gripper position plus the plan's actions, clipped to the workspace: the
                robot knows its own gripper, so this is exact (proprioception; default)

Goal image arm pose (--goal-arm):
    behind  gripper just behind the block at the goal, on the side it pushes from (default)
    start   gripper at its start point, far from the block
    park    gripper at the fixed parking spot, out of the way

Tasks, start procedure and control loop are the CEM benchmark's (sim/env.py, planning/mpc.py) with the
same seeds, so results compare directly with the position MLP on the same tasks. With --perturb-step
the block is teleported mid-run (as in eval_cem.py's "MPC + Perturb"); the controller notices when the
probe reads the block far from where the model predicted it, and replans from scratch.

Usage:
    python scripts/eval/eval_visual_mpc.py --suite hard --trials 100      # final configuration (the defaults)
    python scripts/eval/eval_visual_mpc.py --suite hard --trials 30 --perturb-step 15 --gifs 3
    python scripts/eval/eval_visual_mpc.py --ckpt checkpoints/dino_wm_small.pt --probe checkpoints/token_probe_2k.pt \
        --goal-from image --gripper-from probe                            # the shipped small model's setup
    python scripts/eval/eval_visual_mpc.py --suite standard --trials 10 --cost token     # goal-image token cost
    python scripts/eval/eval_visual_mpc.py --suite standard --trials 10 --cost weighted
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models.device import get_device
from models.dino_encoder import DinoEncoder
from models.dino_wm import TokenPredictor
from models.probe import load_probe
from planning.cem import CEMPlanner
from planning.mpc import POSITION_SURPRISE_M, MPCAgent, run_trial, summarize_trials
from planning.visual_mpc import (
    GOAL_ARM_POSES,
    VISUAL_COSTS,
    WEIGHT_FLOOR,
    TokenWorldModel,
    VisualObserver,
    goal_token_weights,
    make_visual_cost,
    probe_block_surprise,
    read_goal_from_pixels,
    render_goal_image,
)
from sim.camera import CameraRig
from sim.config import RENDERS_DIR, VISION_CAMERA, VISION_CROP, X_RANGE, Y_RANGE, repo_path
from sim.env import TASK_SUITES, PushEnv, sample_tasks
from sim.robot import load_model
from sim.utils import save_gif, side_by_side


def plot_results(results, out_path, title):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_show = min(4, len(results))
    fig = plt.figure(figsize=(13, 3.2 * n_show))
    grid = fig.add_gridspec(n_show, 4, width_ratios=[1, 1, 1, 1.4])
    for i in range(n_show):
        r = results[i]
        for j, (img, name) in enumerate(zip(r["images"], ("start", "goal image", "final"))):
            ax = fig.add_subplot(grid[i, j])
            ax.imshow(img)
            ax.set_title(f"task {i}: {name}" + (f" ({100 * r['dist']:.1f} cm)" if j == 2 else ""), fontsize=9)
            ax.axis("off")
    ax = fig.add_subplot(grid[:, 3])
    for r in results:
        color = "#2ca02c" if r["success"] else "#d62728"
        ax.plot(r["ee_traj"][:, 0], r["ee_traj"][:, 1], ":", color="gray", alpha=0.6, linewidth=1)
        ax.plot(r["traj"][:, 0], r["traj"][:, 1], "-", color=color, alpha=0.7, linewidth=1.5)
        ax.scatter([r["traj"][0, 0]], [r["traj"][0, 1]], color="black", s=14, zorder=4)
        ax.scatter([r["goal"][0]], [r["goal"][1]], color=color, marker="*", s=80, zorder=5)
    ax.set_xlim(X_RANGE[0] - 0.02, X_RANGE[1] + 0.02)
    ax.set_ylim(Y_RANGE[0] - 0.02, Y_RANGE[1] + 0.02)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visual MPC benchmark with DINO-WM.")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "dino_wm_final_a.pt")
    parser.add_argument("--suite", choices=TASK_SUITES, default="hard")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--tol", type=float, default=0.020, help="success distance to the goal (m)")
    parser.add_argument("--goal-arm", choices=GOAL_ARM_POSES, default="behind")
    parser.add_argument("--cost", choices=VISUAL_COSTS, default="contact")
    parser.add_argument("--weight-floor", type=float, default=WEIGHT_FLOOR, help="weighted cost: weight of non-block tokens")
    parser.add_argument("--probe", type=Path, default=ROOT / "checkpoints" / "token_probe_final.pt",
                        help="token probe for the probe costs and for perturbation detection")
    parser.add_argument("--ee-shaping", type=float, default=0.15,
                        help="probe costs: pull toward the pushing spot behind the block; 0 = block-only cost")
    parser.add_argument("--goal-from", choices=("image", "pixels", "true"), default="pixels",
                        help="probe costs: goal position read out of the goal image by the probe or by the "
                             "red-pixel detector, or the exact one")
    parser.add_argument("--gripper-from", choices=("probe", "kinematics"), default="kinematics",
                        help="probe costs: gripper positions read by the probe, or from kinematics")
    parser.add_argument("--perturb-step", type=int, default=None, help="teleport the block at this step")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--elites", type=int, default=32)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--gifs", type=int, default=0, help="save GIFs (camera | goal image) of the first N trials")
    parser.add_argument("--gif-dir", type=Path, default=RENDERS_DIR / "visual_mpc")
    parser.add_argument("--plot", type=Path, default=None, help="default: renders/visual_mpc_<suite>[_<cost>].png")
    parser.add_argument("--json", type=Path, default=None, help="also save the summary and per-trial results")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    use_probe = args.cost in ("probe", "contact") or args.perturb_step is not None
    if use_probe and not args.probe.exists():
        parser.error(f"no token probe at {args.probe}: train one with python scripts/train/train_probe.py")

    device = get_device(args.device)
    predictor, meta = TokenPredictor.load_checkpoint(args.ckpt, device=device)
    encoder = DinoEncoder(meta.get("encoder", "dinov2_vits14"), pool_grid=meta.get("grid", 8), device=device)
    probe = load_probe(args.probe, device=device)[0] if use_probe else None
    model = load_model()
    env = PushEnv(model)
    rig = CameraRig(model, cameras={VISION_CAMERA: VISION_CROP})
    wm = TokenWorldModel(predictor)
    observer = VisualObserver(rig, encoder, wm)
    planner = CEMPlanner(horizon=args.horizon, num_samples=args.samples, num_elites=args.elites,
                         num_iters=args.iters, device=device)
    if probe is not None:  # replan from scratch when the block is not where the model expected it
        agent = MPCAgent(planner, wm, surprise_fn=probe_block_surprise(probe, wm),
                         surprise_threshold=POSITION_SURPRISE_M)
    else:
        agent = MPCAgent(planner, wm)
    tasks = sample_tasks(args.trials, seed=100, suite=args.suite)
    suffix = "" if args.cost == "token" else f"_{args.cost}"
    plot = args.plot or RENDERS_DIR / f"visual_mpc_{args.suite}{suffix}.png"

    cost_note = f"cost: {args.cost}"
    if args.cost in ("probe", "contact"):
        cost_note += f" (ee shaping {args.ee_shaping}, goal from {args.goal_from}, gripper from {args.gripper_from})"
    elif args.cost == "weighted":
        cost_note += f" (weight floor {args.weight_floor})"
    print(f"=== Visual MPC with DINO-WM ({args.suite}: {args.trials} tasks, success <= {100 * args.tol:g} cm, "
          f"max {args.max_steps} steps, goal arm: {args.goal_arm}, {cost_note}"
          + (f", perturbation at step {args.perturb_step}" if args.perturb_step is not None else "") + ") ===")
    print(f"CEM: horizon {args.horizon}, {args.samples} samples, {args.elites} elites, {args.iters} iterations | "
          f"{args.ckpt.name} (epoch {meta.get('best_epoch') or meta.get('epoch')}, history {predictor.history})\n",
          flush=True)

    gripper_source = (lambda: wm.gripper_xy) if args.gripper_from == "kinematics" else None
    results, trials, goal_errors, n_goal_fallbacks = [], [], [], 0
    t_start = time.time()
    for i, task in enumerate(tasks):
        env.reset(task)  # the goal image shows the scene as it is at the start, block moved to the goal
        goal_img = render_goal_image(model, env.data, rig, task, env.q, args.goal_arm)
        weights = (goal_token_weights(model, env.data, rig, observer, task, env.q, args.weight_floor)
                   if args.cost == "weighted" else None)
        goal_xy = task.goal_xy if args.goal_from == "true" else None
        if args.goal_from == "pixels" and args.cost in ("probe", "contact"):
            goal_xy, _ = read_goal_from_pixels(model, env.data, rig, task, env.q)
            n_goal_fallbacks += goal_xy is None  # block hidden in every goal image: the probe reads it
        cost_fn, goal_used = make_visual_cost(args.cost, observer.encode(goal_img), probe, predictor,
                                              goal_xy=goal_xy, ee_shaping=args.ee_shaping, token_weights=weights,
                                              gripper_source=gripper_source)
        if goal_used is not None:
            goal_errors.append(100 * float(np.linalg.norm(goal_used - task.goal_xy)))
        r = run_trial(env, agent, observer, task, cost_fn, max_steps=args.max_steps, perturb_step=args.perturb_step,
                      tol=args.tol, seed=i, record=lambda e: rig.capture(e.data)[VISION_CAMERA])
        if i < args.gifs:
            name = f"{args.suite}_{args.cost}_task{i:02d}_{'win' if r.success else 'fail'}.gif"
            save_gif(args.gif_dir / name, [side_by_side(f, goal_img) for f in r.frames], fps=6)
        trials.append(r)
        results.append({"success": r.success, "dist": r.final_dist, "steps": r.steps, "traj": r.block_traj,
                        "ee_traj": r.ee_traj, "goal": task.goal_xy, "images": (r.frames[0], goal_img, r.frames[-1])})
        r.frames.clear()

        start_d = np.linalg.norm(r.block_traj[0] - task.goal_xy)
        note = f" | {r.n_perturbations} replans" if probe is not None else ""
        if weights is not None:
            note += f" | block tokens {int((weights > 0.5).sum()):2d}"
        if goal_used is not None:
            note += f" | goal read {100 * np.linalg.norm(goal_used - task.goal_xy):.1f} cm off"
        print(f"task {i:2d} | {'OK  ' if r.success else 'FAIL'} | start {100 * start_d:5.1f} cm -> "
              f"final {100 * r.final_dist:5.1f} cm | {r.steps:2d} steps | "
              f"plan {np.mean(r.plan_times_ms) if r.plan_times_ms else 0:5.0f} ms | "
              f"success so far {100 * np.mean([x['success'] for x in results]):5.1f}% | "
              f"{(time.time() - t_start) / 60:5.1f} min{note}", flush=True)

    summary = summarize_trials(trials)
    dists = np.array([r["dist"] for r in results])
    print(f"\nSuccess {100 * summary['success_rate']:.1f}% | final distance mean {100 * dists.mean():.2f} cm, "
          f"median {100 * np.median(dists):.2f} cm | mean steps {summary['mean_steps']:.1f} | "
          f"plan {summary['mean_plan_ms']:.0f} ms/step")
    goal_note = None
    if goal_errors:
        goal_note = {"mean_cm": float(np.mean(goal_errors)), "max_cm": float(np.max(goal_errors)),
                     "pixel_fallbacks": n_goal_fallbacks}
        print(f"Goal read {goal_note['mean_cm']:.2f} cm off on average (max {goal_note['max_cm']:.2f} cm)"
              + (f", block hidden in {n_goal_fallbacks} goal image(s): read by the probe" if n_goal_fallbacks else ""))
    plot_results(results, plot, f"Visual MPC, DINO-WM ({args.suite}, {args.cost} cost)\n"
                                f"{100 * summary['success_rate']:.0f}% success | block: solid, gripper: dotted")
    print(f"Saved plot: {plot}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "suite": args.suite, "trials": args.trials, "max_steps": args.max_steps, "tol": args.tol,
            "cost": args.cost, "ee_shaping": args.ee_shaping, "goal_from": args.goal_from,
            "gripper_from": args.gripper_from, "goal_arm": args.goal_arm,
            "weight_floor": args.weight_floor if args.cost == "weighted" else None,
            "perturb_step": args.perturb_step, "checkpoint": repo_path(args.ckpt), "history": predictor.history,
            "proprio": bool(getattr(predictor, "use_proprio", False)),
            "probe": repo_path(args.probe) if probe is not None else None,
            "cem": {"horizon": args.horizon, "samples": args.samples, "elites": args.elites, "iters": args.iters},
            "summary": {**summary, "median_dist_cm": 100 * float(np.median(dists))},
            "goal_error": goal_note,
            "per_trial": [{"success": bool(r["success"]), "final_dist_cm": 100 * r["dist"], "steps": r["steps"]}
                          for r in results],
        }, indent=2))
        print(f"Saved JSON: {args.json}")
    rig.close()


if __name__ == "__main__":
    main()
