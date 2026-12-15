"""Visual MPC benchmark: CEM planning with the DINO-WM token predictor, from camera images only.

At every step the front camera frame is encoded by frozen DINOv2 (8x8 tokens). CEM samples action
plans, DINO-WM imagines the tokens of each plan's future frames, and the cost is the token distance
to a goal image: the same scene rendered with the block at the goal. The first action of the best
plan is executed, and planning starts again from the new frame. The planner never sees positions;
they are read from the simulator only to score success.

Goal image arm pose (--goal-arm):
    behind  gripper just behind the block at the goal, on the side it pushes from (default)
    start   gripper at its start point, far from the block

Tasks are the CEM benchmark suites with the same seed, so results compare directly with the
position MLP on the same tasks.

Usage:
    python scripts/eval/eval_visual_mpc.py --suite hard --trials 50
    python scripts/eval/eval_visual_mpc.py --suite hard --trials 5 --samples 256 --iters 4
    python scripts/eval/eval_visual_mpc.py --suite standard --trials 10 --cost weighted
    python scripts/eval/eval_visual_mpc.py --suite standard --trials 10 --cost probe

Costs (--cost):
    token     MSE between imagined tokens and the goal image's tokens (default)
    weighted  the same MSE, weighted toward the tokens where the block is and where it must go
    probe     the position MLP's push cost on block and gripper positions that probes read from the
              imagined tokens: a diagnostic that separates the world model's quality from the image cost's
              (--ee-shaping 0 keeps only the block term)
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
from models.dino_encoder import DinoEncoder
from models.dino_wm import TokenPredictor
from planning.cem import CEMPlanner, make_position_push_cost
from scripts.eval.eval_cem import sample_tasks, start_task
from sim.camera import CameraRig
from sim.config import ACTION_DT, RENDERS_DIR, TIP_Z, VISION_CAMERA, VISION_CROP, X_RANGE, Y_RANGE
from sim.robot import load_model, move_joints_smooth, set_block_pose, solve_ik


def render_goal(model, data, rig, task, q, goal_arm="behind"):
    """Render the goal image: the current scene with the block moved to the goal."""
    (bx, by, byaw), goal_xy, _ = task
    g = mujoco.MjData(model)
    g.qpos[:] = data.qpos
    set_block_pose(model, g, float(goal_xy[0]), float(goal_xy[1]), byaw)
    if goal_arm == "behind":
        push_dir = (goal_xy - np.array([bx, by])) / np.linalg.norm(goal_xy - np.array([bx, by]))
        tip = np.clip(goal_xy - 0.045 * push_dir, [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])
        g.qpos[:7] = solve_ik(model, g, np.array([tip[0], tip[1], TIP_Z]), q)
    mujoco.mj_forward(model, g)
    return rig.capture(g)[VISION_CAMERA]


def make_token_rollout(wm):
    """Planner adapter: the 'state' is the flattened token history plus the past actions."""
    h = wm.history
    shape = (h, wm.n_tokens, wm.config["token_dim"])
    n_z = int(np.prod(shape))

    def pack(z_hist, a_hist):
        return torch.cat([z_hist.flatten(), a_hist.flatten()])

    def rollout(states, actions):
        k = states.shape[0]
        z_hist = states[:, :n_z].reshape(k, *shape)
        a_hist = states[:, n_z:].reshape(k, h - 1, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=states.is_cuda):
            return wm.rollout(z_hist, a_hist, actions).float()

    return pack, rollout


def make_token_cost(goal_z, weights=None):
    """Token MSE to the goal: final imagined frame plus a quarter of the mean over the horizon.

    weights: optional (N,) per-token weights; the cost becomes their weighted mean over tokens.
    """
    w = None if weights is None else weights / weights.sum()

    def cost_fn(z_pred, actions):
        per_token = ((z_pred - goal_z) ** 2).mean(dim=-1)  # (K, H_plan, N)
        d = per_token.mean(dim=-1) if w is None else (per_token * w).sum(dim=-1)
        return d[:, -1] + 0.25 * d.mean(dim=-1)
    return cost_fn


def block_token_weights(z_start, z_goal_arm_start, floor):
    """Per-token weights from the start frame vs the goal image with the arm left at its start pose.

    Only the block differs between these two images, so the tokens that change are where the block is
    now and where it must go. Every other token keeps a small floor weight.
    """
    change = ((z_start - z_goal_arm_start) ** 2).mean(dim=-1)  # (N,)
    return (change / change.max()).clamp(min=floor)


PROBE_TARGETS = {"block": "block_xy", "gripper": "ee_xy"}


def load_probe(ckpt, meta, data_dir, n_frames, device, target="block"):
    """Position probe (ConvProbe) for the block or the gripper, trained on real training tokens.

    Cached next to the checkpoint, so it is trained once.
    """
    from scripts.eval.encoder_test import ConvProbe, train_conv_probe
    from scripts.train.train_dino_wm import load_token_dataset

    cache = ckpt.with_name(f"{ckpt.stem}_{target}_probe.pt")
    if cache.exists():
        payload = torch.load(cache, map_location=device, weights_only=False)
        print(f"{target.capitalize()} probe: {cache.name}")
    else:
        data_dir = Path(str(data_dir or meta.get("data_dir", "data/token_dataset_5k")).replace("\\", "/"))
        if not data_dir.is_absolute():
            data_dir = ROOT / data_dir
        tokens, frames = load_token_dataset(data_dir)
        is_train = np.concatenate([np.full(n, s == "train") for n, s in zip(frames["ep_len"], frames["ep_split"])])
        tr = np.where(is_train)[0]
        if len(tr) > n_frames:  # same subsample as the DINO-WM evaluation
            tr = np.sort(np.random.default_rng(0).choice(tr, n_frames, replace=False))
        print(f"Training {target} probe on {len(tr)} real training frames from {data_dir} ...", flush=True)
        probe, y_mean, y_std = train_conv_probe(tokens[tr], frames[PROBE_TARGETS[target]][tr], device=device)
        payload = {"state_dict": probe.state_dict(), "y_mean": y_mean, "y_std": y_std,
                   "n_tokens": tokens.shape[1], "embed_dim": tokens.shape[2]}
        torch.save(payload, cache)
        print(f"Saved {target} probe: {cache.name}")
    probe = ConvProbe(payload["embed_dim"], payload["n_tokens"]).to(device)
    probe.load_state_dict(payload["state_dict"])
    probe.eval()
    y_mean = torch.as_tensor(payload["y_mean"], dtype=torch.float32, device=device)
    y_std = torch.as_tensor(payload["y_std"], dtype=torch.float32, device=device)
    return probe, y_mean, y_std


def make_probe_cost(wm, probes, goal_xy, ee_shaping=0.15):
    """The position MLP's push cost, on gripper and block positions read from imagined tokens by probes.

    probes: {"block": (probe, y_mean, y_std), "gripper": (...)}. ee_shaping weighs the term that pulls
    the gripper behind the block; 0 = block-only cost.
    """
    push_cost = make_position_push_cost(goal_xy, ee_shaping=ee_shaping)

    def read(name, z):
        probe, y_mean, y_std = probes[name]
        return probe(z) * y_std + y_mean

    def cost_fn(z_pred, actions):
        k, h = z_pred.shape[:2]
        with torch.no_grad():
            z = wm.denormalize(z_pred.float()).flatten(0, 1)
            block = read("block", z).view(k, h, 2)
            ee = read("gripper", z).view(k, h, 2)  # also used by the workspace-bounds penalty
        # 6D states [ee_x, ee_y, bx, by, cos, sin]; the push cost skips index 0 (the current state)
        traj = torch.cat([ee, block, torch.zeros_like(block)], dim=-1)
        return push_cost(torch.cat([traj[:, :1], traj], dim=1), actions)
    return cost_fn


def run_trial(model, wm, encoder, rig, planner, task, max_steps=60, tol=0.020, goal_arm="behind",
              cost="token", probes=None, weight_floor=0.02, ee_shaping=0.15):
    _, goal_xy, _ = task
    data, target, q = start_task(model, task)
    device = planner.device

    def encode(img):
        return wm.normalize(encoder.encode_images(img[None], crop=None).to(device))[0]

    def observe():
        img = rig.capture(data)[VISION_CAMERA]
        return img, encode(img)

    goal_img = render_goal(model, data, rig, task, q, goal_arm)
    goal_z = encode(goal_img)
    start_img, z = observe()
    n_block_tokens = None
    if cost == "token":
        cost_fn = make_token_cost(goal_z)
    elif cost == "weighted":
        weights = block_token_weights(z, encode(render_goal(model, data, rig, task, q, "start")), weight_floor)
        n_block_tokens = int((weights > 0.5).sum())
        cost_fn = make_token_cost(goal_z, weights)
    else:
        cost_fn = make_probe_cost(wm, probes, goal_xy, ee_shaping)
    pack, rollout = make_token_rollout(wm)

    z_hist = z[None].repeat(wm.history, 1, 1)
    a_hist = torch.zeros(wm.history - 1, 2, device=device)
    planner.reset()

    block_traj = [data.body("red_block").xpos[:2].copy()]
    ee_traj = [target[:2].copy()]
    plan_times = []
    for step in range(max_steps):
        dist = float(np.linalg.norm(data.body("red_block").xpos[:2] - goal_xy))
        if dist <= tol:
            break
        t0 = time.perf_counter()
        best, _ = planner.plan(pack(z_hist, a_hist), rollout, cost_fn, warm_start=True)
        plan_times.append(1000.0 * (time.perf_counter() - t0))

        old_xy = target[:2].copy()
        target[:2] = np.clip(target[:2] + best[0].cpu().numpy(), [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])
        q = solve_ik(model, data, target, q)
        move_joints_smooth(model, data, q, ACTION_DT)
        block_traj.append(data.body("red_block").xpos[:2].copy())
        ee_traj.append(target[:2].copy())

        a_exec = torch.as_tensor(target[:2] - old_xy, dtype=torch.float32, device=device)
        _, z = observe()
        z_hist = torch.cat([z_hist[1:], z[None]])
        a_hist = torch.cat([a_hist[1:], a_exec[None]])
    else:
        step = max_steps

    final_img = rig.capture(data)[VISION_CAMERA]
    dist = float(np.linalg.norm(data.body("red_block").xpos[:2] - goal_xy))
    return {
        "success": dist <= tol, "dist": dist, "steps": step, "plan_ms": plan_times,
        "traj": np.asarray(block_traj), "ee_traj": np.asarray(ee_traj), "goal": goal_xy, "images": (start_img, goal_img, final_img),
        "n_block_tokens": n_block_tokens,
    }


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
    ax.set_title(title + "\nblock: solid, gripper: dotted", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visual MPC benchmark with DINO-WM.")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "dino_wm_ms5k.pt")
    parser.add_argument("--suite", choices=["standard", "hard"], default="hard")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--tol", type=float, default=0.020, help="success distance to the goal (m)")
    parser.add_argument("--goal-arm", choices=["behind", "start"], default="behind")
    parser.add_argument("--cost", choices=["token", "weighted", "probe"], default="token",
                        help="token: MSE to the goal tokens | weighted: same, weighted toward the block's tokens | "
                             "probe: MLP push cost on probe-read block and gripper positions (diagnostic)")
    parser.add_argument("--weight-floor", type=float, default=0.02, help="weighted cost: weight of non-block tokens")
    parser.add_argument("--data", type=Path, default=None,
                        help="probe cost: token dataset for the probe (default: the checkpoint's)")
    parser.add_argument("--probe-frames", type=int, default=26000, help="probe cost: training frames for the probe")
    parser.add_argument("--ee-shaping", type=float, default=0.15,
                        help="probe cost: weight of the term pulling the gripper behind the block; 0 = block only")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--elites", type=int, default=32)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--plot", type=Path, default=None, help="default: renders/visual_mpc_<suite>.png")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    device = get_device(args.device)
    wm, meta = TokenPredictor.load_checkpoint(args.ckpt, device=device)
    encoder = DinoEncoder(meta.get("encoder", "dinov2_vits14"), pool_grid=meta.get("grid", 8), device=device)
    model = load_model()
    rig = CameraRig(model, cameras={VISION_CAMERA: VISION_CROP})
    planner = CEMPlanner(horizon=args.horizon, num_samples=args.samples, num_elites=args.elites,
                         num_iters=args.iters, device=device)
    tasks = sample_tasks(args.trials, seed=100, suite=args.suite)
    suffix = "" if args.cost == "token" else f"_{args.cost}"
    plot = args.plot or RENDERS_DIR / f"visual_mpc_{args.suite}{suffix}.png"
    probes = ({t: load_probe(args.ckpt, meta, args.data, args.probe_frames, device, t) for t in PROBE_TARGETS}
              if args.cost == "probe" else None)

    print(f"=== Visual MPC with DINO-WM ({args.suite}: {args.trials} tasks, success <= {100 * args.tol:g} cm, "
          f"max {args.max_steps} steps, goal arm: {args.goal_arm}, cost: {args.cost}) ===")
    print(f"CEM: horizon {args.horizon}, {args.samples} samples, {args.elites} elites, {args.iters} iterations | "
          f"{args.ckpt.name} (epoch {meta.get('best_epoch') or meta.get('epoch')})\n", flush=True)

    results = []
    t_start = time.time()
    for i, task in enumerate(tasks):
        r = run_trial(model, wm, encoder, rig, planner, task, args.max_steps, args.tol, args.goal_arm,
                      args.cost, probes, args.weight_floor, args.ee_shaping)
        results.append(r)
        start_d = np.linalg.norm(r["traj"][0] - r["goal"])
        extra = f" | block tokens {r['n_block_tokens']:2d}" if r["n_block_tokens"] is not None else ""
        print(f"task {i:2d} | {'OK  ' if r['success'] else 'FAIL'} | start {100 * start_d:5.1f} cm -> "
              f"final {100 * r['dist']:5.1f} cm | {r['steps']:2d} steps | "
              f"plan {np.mean(r['plan_ms']) if r['plan_ms'] else 0:5.0f} ms{extra} | "
              f"success so far {100 * np.mean([x['success'] for x in results]):5.1f}% | "
              f"{(time.time() - t_start) / 60:5.1f} min", flush=True)

    succ = np.mean([r["success"] for r in results])
    dists = np.array([r["dist"] for r in results])
    times = np.concatenate([r["plan_ms"] for r in results if r["plan_ms"]])
    print(f"\nSuccess {100 * succ:.1f}% | final distance mean {100 * dists.mean():.2f} cm, "
          f"median {100 * np.median(dists):.2f} cm | mean steps {np.mean([r['steps'] for r in results]):.1f} | "
          f"plan {times.mean():.0f} ms/step")
    plot_results(results, plot, f"Visual MPC ({args.suite}, {args.cost} cost): {100 * succ:.0f}% success")
    print(f"Saved plot: {plot}")
    rig.close()


if __name__ == "__main__":
    main()
