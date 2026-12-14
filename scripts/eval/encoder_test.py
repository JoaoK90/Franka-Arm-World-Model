"""Evaluate frozen DINOv2 ViT-S/14 with a movable green goal disk on the table.

Measures (across crop/full-frame and 16x16 vs 8x8 token pooling):
    1. Cost curve monotonicity & non-flattening over 0-15 cm block shifts (Set A)
    2. Spatial-softmax probe RMSE (cm) for red block, green goal disk, and gripper (Set B)
    3. Arm-distractor ratio: feature distance of 5 cm arm move vs 5 cm block move (Set C)
    4. Inference speed (ms/image)

Saves summary figure to renders/encoder_test.png.

Usage:
    python scripts/eval/encoder_test.py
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
import torch.nn as nn
import torch.nn.functional as F

from models.dino_encoder import DinoEncoder
from sim.config import (
    BLOCK_INIT_X,
    BLOCK_INIT_Y,
    CAM_HEIGHT,
    CAM_WIDTH,
    OVERHEAD_CROP,
    PARK_XY,
    RENDERS_DIR,
    TIP_Z,
    X_RANGE,
    Y_RANGE,
)
from sim.robot import load_model, set_block_pose, solve_ik


def spearman_corr(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float(np.dot(rx, ry) / denom) if denom > 0 else 0.0


class ConvProbe(nn.Module):
    """Lightweight 1x1-bottleneck spatial probe: (B, G*G, D) -> (B, 2) world (x, y).

    Projects each patch from 384 -> 16 dims, then maps the spatial grid directly
    to (x, y) — no softmax saturation, fast and stable even on small datasets.
    """

    def __init__(self, embed_dim, n_tokens, bottleneck=16):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, bottleneck),
            nn.SiLU(),
        )
        self.head = nn.Linear(n_tokens * bottleneck, 2)

    def forward(self, tokens):
        h = self.proj(tokens).flatten(1)
        return self.head(h)


def fit_spatial_probe(feats_train, y_train, feats_test, y_test, device="cuda", steps=400):
    """Train ConvProbe on (N, G*G, D) patch tokens and return test RMSE (cm) + predictions."""
    n_tokens, embed_dim = feats_train.shape[1], feats_train.shape[2]

    y_mean = y_train.mean(axis=0, keepdims=True)
    y_std = y_train.std(axis=0, keepdims=True).clip(min=1e-4)

    xtr = torch.from_numpy(feats_train).to(device)
    ytr_n = torch.from_numpy((y_train - y_mean) / y_std).to(device)
    xte = torch.from_numpy(feats_test).to(device)

    probe = ConvProbe(embed_dim, n_tokens).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(probe(xtr), ytr_n)
        loss.backward()
        opt.step()
        sched.step()

    probe.eval()
    with torch.no_grad():
        pred_te = probe(xte).cpu().numpy() * y_std + y_mean

    err_cm = 100.0 * np.linalg.norm(pred_te - y_test, axis=1)
    return float(np.sqrt(np.mean(err_cm ** 2))), pred_te


def render_pose(model, data, renderer, q_arm, bx, by, byaw=0.0, goal_xy=None):
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    data.qpos[:7] = q_arm
    data.ctrl[:7] = q_arm
    data.ctrl[7] = 0
    data.qpos[7:9] = [0.0, 0.0]
    set_block_pose(model, data, bx, by, byaw)

    site_id = model.site("goal_marker").id
    if goal_xy is not None:
        model.site_pos[site_id] = [goal_xy[0], goal_xy[1], 0.0015]
        model.site_rgba[site_id, 3] = 0.85
    else:
        model.site_rgba[site_id, 3] = 0.0

    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="overhead")
    return renderer.render().copy()


def build_test_sets(model, n_probe=500, seed=0):
    rng = np.random.default_rng(seed=seed)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    q_ready = data.qpos[:7].copy()

    q_park = solve_ik(model, data, np.array([PARK_XY[0], PARK_XY[1], TIP_Z]), q_ready)

    # Set A: displacement curves with a fixed green goal disk on the table
    anchors = [(0.55, 0.0), (0.48, -0.08), (0.60, 0.08)]
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    dists_cm = [0, 1, 2, 3, 4, 5, 7, 10, 15]
    fixed_goal = (0.44, 0.14)

    set_a_imgs, set_a_meta = [], []
    set_b_imgs, set_b_block, set_b_goal, set_b_ee = [], [], [], []
    set_c_imgs = []

    t0 = time.perf_counter()
    with mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH) as renderer:
        # Set A: block shift curves
        for ai, (ax, ay) in enumerate(anchors):
            for di, (dx, dy) in enumerate(dirs):
                for d_cm in dists_cm:
                    bx = np.clip(ax + dx * (d_cm / 100.0), X_RANGE[0], X_RANGE[1])
                    by = np.clip(ay + dy * (d_cm / 100.0), Y_RANGE[0], Y_RANGE[1])
                    if d_cm > 0 and abs(100.0 * np.hypot(bx - ax, by - ay) - d_cm) > 0.2:
                        continue
                    set_a_imgs.append(render_pose(model, data, renderer, q_park, bx, by, 0.0, goal_xy=fixed_goal))
                    set_a_meta.append((ai, di, d_cm))

        # Set B: random block + random green goal disk + random gripper
        for _ in range(n_probe):
            bx = rng.uniform(*BLOCK_INIT_X)
            by = rng.uniform(*BLOCK_INIT_Y)
            byaw = rng.uniform(0.0, 2.0 * np.pi)
            for _ in range(20):
                gx = rng.uniform(*BLOCK_INIT_X)
                gy = rng.uniform(*BLOCK_INIT_Y)
                if np.hypot(gx - bx, gy - by) > 0.05:
                    break
            for _ in range(20):
                ex = rng.uniform(*X_RANGE)
                ey = rng.uniform(*Y_RANGE)
                if np.hypot(ex - bx, ey - by) > 0.06 and np.hypot(ex - gx, ey - gy) > 0.05:
                    break
            q_ee = solve_ik(model, data, np.array([ex, ey, TIP_Z]), q_ready)
            set_b_imgs.append(render_pose(model, data, renderer, q_ee, bx, by, byaw, goal_xy=(gx, gy)))
            set_b_block.append([bx, by])
            set_b_goal.append([gx, gy])
            set_b_ee.append([ex, ey])

        # Set C: arm distractor (block and green disk fixed; arm shifts 5 cm)
        q_c0 = solve_ik(model, data, np.array([0.45, 0.0, TIP_Z]), q_ready)
        set_c_imgs.append(render_pose(model, data, renderer, q_c0, 0.58, 0.05, 0.0, goal_xy=fixed_goal))
        for dx, dy in dirs:
            q_c = solve_ik(model, data, np.array([0.45 + 0.05 * dx, 0.05 * dy, TIP_Z]), q_c0)
            set_c_imgs.append(render_pose(model, data, renderer, q_c, 0.58, 0.05, 0.0, goal_xy=fixed_goal))

    print(
        f"Rendered test sets with green goal disk in {time.perf_counter() - t0:.1f}s "
        f"(Set A={len(set_a_imgs)}, Set B={len(set_b_imgs)}, Set C={len(set_c_imgs)})"
    )
    return (
        np.asarray(set_a_imgs, dtype=np.uint8),
        set_a_meta,
        np.asarray(set_b_imgs, dtype=np.uint8),
        np.asarray(set_b_block, dtype=np.float32),
        np.asarray(set_b_goal, dtype=np.float32),
        np.asarray(set_b_ee, dtype=np.float32),
        np.asarray(set_c_imgs, dtype=np.uint8),
    )


def evaluate_config(encoder, crop, set_a, set_a_meta, set_b, set_b_block, set_b_goal, set_b_ee, set_c):
    t0 = time.perf_counter()
    fa = encoder.encode_images(set_a, crop=crop, batch_size=64).numpy()
    ms_per_img = 1000.0 * (time.perf_counter() - t0) / len(set_a)

    fb = encoder.encode_images(set_b, crop=crop, batch_size=64).numpy()
    fc = encoder.encode_images(set_c, crop=crop, batch_size=64).numpy()

    # 1. Cost curves (Set A)
    curves = {}
    for idx, (ai, di, d_cm) in enumerate(set_a_meta):
        curves.setdefault((ai, di), {})[d_cm] = fa[idx]

    spearmans, ratios_10_5 = [], []
    dist_by_cm = {}
    for pts in curves.values():
        if 0 not in pts:
            continue
        ref = pts[0]
        ds = sorted(pts.keys())
        vals = [float(np.mean((pts[d] - ref) ** 2)) for d in ds]
        for d, v in zip(ds, vals):
            dist_by_cm.setdefault(d, []).append(v)
        sub_d = [d for d in ds if d <= 10]
        sub_v = [vals[i] for i, d in enumerate(ds) if d <= 10]
        if len(sub_d) >= 5:
            spearmans.append(spearman_corr(sub_d, sub_v))
        if 5 in pts and 10 in pts:
            d5 = float(np.mean((pts[5] - ref) ** 2))
            d10 = float(np.mean((pts[10] - ref) ** 2))
            if d5 > 1e-8:
                ratios_10_5.append(d10 / d5)

    mean_curve = {d: float(np.mean(vs)) for d, vs in sorted(dist_by_cm.items())}
    arm_d5 = float(np.mean([np.mean((fc[i] - fc[0]) ** 2) for i in range(1, len(fc))]))
    arm_ratio = arm_d5 / max(mean_curve.get(5, 1e-8), 1e-8)

    # 2. Spatial-softmax probes (Set B: 75% train / 25% test)
    n_train = int(0.75 * len(fb))
    dev = encoder.device
    block_rmse, block_pred = fit_spatial_probe(
        fb[:n_train], set_b_block[:n_train], fb[n_train:], set_b_block[n_train:], device=dev
    )
    goal_rmse, goal_pred = fit_spatial_probe(
        fb[:n_train], set_b_goal[:n_train], fb[n_train:], set_b_goal[n_train:], device=dev
    )
    ee_rmse, _ = fit_spatial_probe(
        fb[:n_train], set_b_ee[:n_train], fb[n_train:], set_b_ee[n_train:], device=dev
    )

    return {
        "n_tokens": fa.shape[1],
        "ms_per_img": ms_per_img,
        "spearman": float(np.mean(spearmans)),
        "ratio_10_5": float(np.mean(ratios_10_5)),
        "arm_ratio": arm_ratio,
        "block_rmse": block_rmse,
        "goal_rmse": goal_rmse,
        "ee_rmse": ee_rmse,
        "mean_curve": mean_curve,
        "block_true": set_b_block[n_train:],
        "block_pred": block_pred,
        "goal_true": set_b_goal[n_train:],
        "goal_pred": goal_pred,
    }


def plot_results(results, sample_img, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    y0, y1, x0, x1 = OVERHEAD_CROP
    axes[0, 0].imshow(sample_img[y0:y1, x0:x1])
    axes[0, 0].set_title(f"Cropped Input with Green Goal Disk ({y1 - y0}x{x1 - x0} -> 224x224)")
    axes[0, 0].axis("off")

    for label, res in results.items():
        ds = sorted(res["mean_curve"].keys())
        norm = res["mean_curve"].get(10, 1.0)
        vs = [res["mean_curve"][d] / max(norm, 1e-8) for d in ds]
        axes[0, 1].plot(ds, vs, "o-", label=label)
    axes[0, 1].set_title("Normalized Feature Cost Curve d(Δ) / d(10 cm)")
    axes[0, 1].set_xlabel("Block shift Δ (cm)")
    axes[0, 1].set_ylabel("Relative feature MSE")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    labels = list(results.keys())
    x = np.arange(len(labels))
    w = 0.26
    axes[1, 0].bar(x - w, [results[k]["block_rmse"] for k in labels], w, label="Red Block", color="#d62728")
    axes[1, 0].bar(x, [results[k]["goal_rmse"] for k in labels], w, label="Green Disk", color="#2ca02c")
    axes[1, 0].bar(x + w, [results[k]["ee_rmse"] for k in labels], w, label="Gripper", color="#1f77b4")
    axes[1, 0].axhline(1.0, color="black", linestyle="--", label="Target <= 1.0 cm")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels, rotation=12)
    axes[1, 0].set_title("Spatial Probe RMSE (cm)")
    axes[1, 0].set_ylabel("RMSE (cm)")
    axes[1, 0].grid(axis="y", alpha=0.3)
    axes[1, 0].legend()

    best_name = min(results.keys(), key=lambda k: results[k]["block_rmse"])
    best = results[best_name]
    ax = axes[1, 1]
    ax.scatter(best["block_true"][:, 0], best["block_true"][:, 1], color="#d62728", alpha=0.5, s=20, label="block true")
    ax.scatter(best["block_pred"][:, 0], best["block_pred"][:, 1], color="#d62728", marker="x", s=25, label="block pred")
    ax.scatter(best["goal_true"][:, 0], best["goal_true"][:, 1], color="#2ca02c", alpha=0.5, s=20, label="goal true")
    ax.scatter(best["goal_pred"][:, 0], best["goal_pred"][:, 1], color="#2ca02c", marker="x", s=25, label="goal pred")
    ax.set_title(
        f"Best ({best_name}): Blk={best['block_rmse']:.2f} cm | Goal={best['goal_rmse']:.2f} cm"
    )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate DINOv2 encoder + spatial probe with green goal disk.")
    parser.add_argument("--model", type=str, default="dinov2_vits14")
    parser.add_argument("--n-probe", type=int, default=500)
    parser.add_argument("--plot", type=Path, default=RENDERS_DIR / "encoder_test.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Encoder Test ({args.model}) with Green Goal Disk on {device}")

    model = load_model()
    set_a, set_a_meta, set_b, set_b_block, set_b_goal, set_b_ee, set_c = build_test_sets(
        model, n_probe=args.n_probe
    )

    configs = [
        ("crop + 16x16", OVERHEAD_CROP, None),
        ("crop + 8x8", OVERHEAD_CROP, 8),
        ("full + 16x16", None, None),
        ("full + 8x8", None, 8),
    ]

    encoder = DinoEncoder(model_name=args.model, pool_grid=None, device=device)

    print(
        f"\n{'Config':<14s} | {'Tok':>4s} | {'Spear':>6s} | {'d10/d5':>6s} | "
        f"{'BlkRMSE':>7s} | {'GoalRMS':>7s} | {'EERMSE':>7s} | {'Arm/Blk':>7s} | {'ms/img':>6s}"
    )
    print("-" * 88)

    results = {}
    for label, crop, pool_grid in configs:
        encoder.pool_grid = pool_grid
        res = evaluate_config(
            encoder, crop, set_a, set_a_meta, set_b, set_b_block, set_b_goal, set_b_ee, set_c
        )
        results[label] = res
        print(
            f"{label:<14s} | {res['n_tokens']:4d} | {res['spearman']:6.3f} | "
            f"{res['ratio_10_5']:6.2f} | {res['block_rmse']:5.2f}cm | "
            f"{res['goal_rmse']:5.2f}cm | {res['ee_rmse']:5.2f}cm | "
            f"{res['arm_ratio']:6.2f}x | {res['ms_per_img']:6.1f}"
        )

    plot_results(results, set_b[0], args.plot)
    print(f"\nSaved encoder test plot: {args.plot}")


if __name__ == "__main__":
    main()
