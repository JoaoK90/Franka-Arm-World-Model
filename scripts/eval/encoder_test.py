"""Evaluate frozen DINOv2 ViT-S/14 on the vision camera (sim.config.VISION_CAMERA) with a green goal disk.

Measures (across crop/full-frame and 16x16 vs 8x8 token pooling):
    1. Cost curve monotonicity & non-flattening over 0-15 cm block shifts (Set A)
    2. ConvProbe localization error (cm) for red block, green goal disk, and gripper (Set B).
       The block error is also reported on scenes where at least half of the block is visible
       (the arm can hide it, and then no encoder can locate it) and as a median.
    3. Arm-distractor ratio: feature distance of 5 cm arm move vs 5 cm block move (Set C)
    4. Inference speed (ms/image)
    5. Optional (--dataset): the same block probe on real pushing frames of the image dataset,
       split by episode.

Saves summary figure to renders/encoder_test.png.

Usage:
    python scripts/eval/encoder_test.py
    python scripts/eval/encoder_test.py --dataset data/img_dataset_5k --dataset-frames 30000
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

from models.device import get_device
from models.dino_encoder import DinoEncoder
from sim.config import (
    BLOCK_INIT_X,
    BLOCK_INIT_Y,
    CAM_HEIGHT,
    CAM_WIDTH,
    PARK_XY,
    RENDERS_DIR,
    TIP_Z,
    VISION_CAMERA,
    VISION_CROP,
    X_RANGE,
    Y_RANGE,
)
from sim.robot import load_model, set_block_pose, set_goal_marker, solve_ik


def spearman_corr(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float(np.dot(rx, ry) / denom) if denom > 0 else 0.0


class ConvProbe(nn.Module):
    """1x1-bottleneck spatial probe mapping (B, G*G, D) patch tokens to (B, 2) world (x, y).

    Each token is projected to a few channels, then a small MLP reads the flattened map. A purely
    linear head on the same map decodes the block about 1.4x worse on real pushing frames.
    """

    def __init__(self, embed_dim, n_tokens, bottleneck=32, hidden=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, bottleneck),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(n_tokens * bottleneck, hidden), nn.SiLU(), nn.Linear(hidden, 2))

    def forward(self, tokens):
        h = self.proj(tokens).flatten(1)
        return self.head(h)


def train_conv_probe(feats_train, y_train, device=None, steps=4000, batch_size=256):
    """Train ConvProbe on (N, G*G, D) patch tokens; returns (probe, y_mean, y_std) for de-normalizing outputs.

    Features stay on the CPU (numpy or torch, fp16 is fine) and move to the device one mini-batch
    at a time, so the probe can train on every frame of the image dataset.
    """
    device = get_device(device)
    n_tokens, embed_dim = feats_train.shape[1], feats_train.shape[2]

    y_mean = y_train.mean(axis=0, keepdims=True)
    y_std = y_train.std(axis=0, keepdims=True).clip(min=1e-4)

    xtr = torch.as_tensor(feats_train)
    ytr_n = torch.from_numpy((y_train - y_mean) / y_std).float()

    torch.manual_seed(0)
    probe = ConvProbe(embed_dim, n_tokens).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    gen = torch.Generator().manual_seed(0)
    for _ in range(steps):
        idx = torch.randint(len(xtr), (batch_size,), generator=gen)
        loss = F.mse_loss(probe(xtr[idx].to(device).float()), ytr_n[idx].to(device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        sched.step()

    probe.eval()
    return probe, y_mean, y_std


def fit_conv_probe(feats_train, y_train, feats_test, y_test, device=None, steps=4000, batch_size=256):
    """Train ConvProbe on (N, G*G, D) patch tokens and return test RMSE (cm) + predictions."""
    device = get_device(device)
    probe, y_mean, y_std = train_conv_probe(feats_train, y_train, device, steps, batch_size)
    xte = torch.as_tensor(feats_test)
    with torch.no_grad():
        chunks = [probe(xte[i : i + 1024].to(device).float()).cpu() for i in range(0, len(xte), 1024)]
        pred_te = torch.cat(chunks).numpy() * y_std + y_mean

    err_cm = 100.0 * np.linalg.norm(pred_te - y_test, axis=1)
    return float(np.sqrt(np.mean(err_cm ** 2))), pred_te


def render_pose(model, data, renderer, q_arm, bx, by, byaw=0.0, goal_xy=None):
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    data.qpos[:7] = q_arm
    data.ctrl[:7] = q_arm
    data.ctrl[7] = 0
    data.qpos[7:9] = [0.0, 0.0]
    set_block_pose(model, data, bx, by, byaw)
    set_goal_marker(model, data, goal_xy, visible=goal_xy is not None, alpha=0.85)

    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=VISION_CAMERA)
    return renderer.render().copy()


def block_visible_fraction(model, data, seg_renderer, crop=VISION_CROP):
    """Fraction of the red block's pixels (inside the crop) that the arm does not hide, from segmentation renders."""
    block_geom = model.body_geomadr[model.body("red_block").id]
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    y0, y1, x0, x1 = crop
    counts = []
    for show_arm in (False, True):
        opt = mujoco.MjvOption()
        opt.geomgroup[2] = int(show_arm)  # geom group 2 = Panda visual meshes
        seg_renderer.update_scene(data, camera=VISION_CAMERA, scene_option=opt)
        seg = seg_renderer.render()[y0:y1, x0:x1]
        counts.append(int(np.sum((seg[..., 0] == block_geom) & (seg[..., 1] == geom_type))))
    return counts[1] / counts[0] if counts[0] else 0.0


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
    set_b_imgs, set_b_block, set_b_goal, set_b_ee, set_b_vis = [], [], [], [], []
    set_c_imgs = []

    t0 = time.perf_counter()
    seg_renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
    seg_renderer.enable_segmentation_rendering()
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
            set_b_vis.append(block_visible_fraction(model, data, seg_renderer))

        # Set C: arm distractor (block and green disk fixed; arm shifts 5 cm)
        q_c0 = solve_ik(model, data, np.array([0.45, 0.0, TIP_Z]), q_ready)
        set_c_imgs.append(render_pose(model, data, renderer, q_c0, 0.58, 0.05, 0.0, goal_xy=fixed_goal))
        for dx, dy in dirs:
            q_c = solve_ik(model, data, np.array([0.45 + 0.05 * dx, 0.05 * dy, TIP_Z]), q_c0)
            set_c_imgs.append(render_pose(model, data, renderer, q_c, 0.58, 0.05, 0.0, goal_xy=fixed_goal))

    seg_renderer.close()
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
        np.asarray(set_b_vis, dtype=np.float32),
        np.asarray(set_c_imgs, dtype=np.uint8),
    )


def evaluate_config(encoder, crop, set_a, set_a_meta, set_b, set_b_block, set_b_goal, set_b_ee, set_b_vis, set_c):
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

    # 2. ConvProbes (Set B: 75% train / 25% test)
    n_train = int(0.75 * len(fb))
    dev = encoder.device
    block_rmse, block_pred = fit_conv_probe(
        fb[:n_train], set_b_block[:n_train], fb[n_train:], set_b_block[n_train:], device=dev
    )
    goal_rmse, goal_pred = fit_conv_probe(
        fb[:n_train], set_b_goal[:n_train], fb[n_train:], set_b_goal[n_train:], device=dev
    )
    ee_rmse, _ = fit_conv_probe(
        fb[:n_train], set_b_ee[:n_train], fb[n_train:], set_b_ee[n_train:], device=dev
    )
    block_err = 100.0 * np.linalg.norm(block_pred - set_b_block[n_train:], axis=1)
    visible = set_b_vis[n_train:] >= 0.5

    return {
        "n_tokens": fa.shape[1],
        "ms_per_img": ms_per_img,
        "spearman": float(np.mean(spearmans)),
        "ratio_10_5": float(np.mean(ratios_10_5)),
        "arm_ratio": arm_ratio,
        "block_rmse": block_rmse,
        "block_rmse_visible": float(np.sqrt(np.mean(block_err[visible] ** 2))) if visible.any() else float("nan"),
        "block_median": float(np.median(block_err)),
        "visible_frac": float(np.mean(visible)),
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

    y0, y1, x0, x1 = VISION_CROP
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
    w = 0.2
    axes[1, 0].bar(x - 1.5 * w, [results[k]["block_rmse"] for k in labels], w, label="Red Block", color="#d62728")
    axes[1, 0].bar(x - 0.5 * w, [results[k]["block_rmse_visible"] for k in labels], w,
                   label="Red Block (>= half visible)", color="#f4a6a6")
    axes[1, 0].bar(x + 0.5 * w, [results[k]["goal_rmse"] for k in labels], w, label="Green Disk", color="#2ca02c")
    axes[1, 0].bar(x + 1.5 * w, [results[k]["ee_rmse"] for k in labels], w, label="Gripper", color="#1f77b4")
    axes[1, 0].axhline(1.0, color="black", linestyle="--", label="Target <= 1.0 cm")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels, rotation=12)
    axes[1, 0].set_title("ConvProbe RMSE (cm)")
    axes[1, 0].set_ylabel("RMSE (cm)")
    axes[1, 0].grid(axis="y", alpha=0.3)
    axes[1, 0].legend(fontsize=8)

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


def pool_tokens(tokens, grid):
    """Average-pool (N, G*G, D) patch tokens to (N, grid*grid, D), keeping the dtype."""
    n, t, d = tokens.shape
    g = int(round(t ** 0.5))
    feat_map = tokens.float().transpose(1, 2).reshape(n, d, g, g)
    return F.adaptive_avg_pool2d(feat_map, (grid, grid)).flatten(2).transpose(1, 2).to(tokens.dtype)


def probe_dataset_frames(encoder, dataset_dir, n_frames=None, seed=0):
    """Block probe on real pushing frames (stored already cropped), split 75/25 by episode.

    Uses every frame unless `n_frames` is given. Each episode is encoded once at 16x16 and kept in
    fp16 (~4.5 GB for 1,000 episodes); the 8x8 tokens are pooled from it.
    """
    files = sorted(Path(dataset_dir).glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"No ep_*.npz files found in {dataset_dir}")
    rng = np.random.default_rng(seed)
    files = [files[i] for i in rng.permutation(len(files))]
    n_train_eps = int(0.75 * len(files))
    per_ep = None if n_frames is None else max(1, int(np.ceil(n_frames / len(files))))

    pool_grid = encoder.pool_grid
    encoder.pool_grid = None
    splits = {"train": ([], []), "test": ([], [])}
    for k, path in enumerate(files):
        with np.load(path) as ep:
            images, block_pos = ep[f"images_{VISION_CAMERA}"], ep["block_pos"]
        if per_ep is not None:
            idx = rng.choice(len(images), size=min(per_ep, len(images)), replace=False)
            images, block_pos = images[idx], block_pos[idx]
        split = splits["train" if k < n_train_eps else "test"]
        split[0].append(encoder.encode_images(images, crop=None).half())
        split[1].append(block_pos)
    encoder.pool_grid = pool_grid
    f16_tr, y_tr = torch.cat(splits["train"][0]), np.concatenate(splits["train"][1])
    f16_te, y_te = torch.cat(splits["test"][0]), np.concatenate(splits["test"][1])

    out = {}
    for grid in (16, 8):
        f_tr = f16_tr if grid == 16 else pool_tokens(f16_tr, grid)
        f_te = f16_te if grid == 16 else pool_tokens(f16_te, grid)
        rmse, pred = fit_conv_probe(f_tr, y_tr, f_te, y_te, device=encoder.device)
        err = 100.0 * np.linalg.norm(pred - y_te, axis=1)
        axis_rmse = 100.0 * np.sqrt(np.mean((pred - y_te) ** 2, axis=0))
        out[f"{grid}x{grid}"] = (rmse, float(np.median(err)), axis_rmse, len(y_tr), len(y_te))
    return out


def main():
    parser = argparse.ArgumentParser(description="Evaluate DINOv2 encoder + ConvProbe with green goal disk.")
    parser.add_argument("--model", type=str, default="dinov2_vits14")
    parser.add_argument("--n-probe", type=int, default=2000)
    parser.add_argument("--plot", type=Path, default=RENDERS_DIR / "encoder_test.png")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    parser.add_argument("--dataset", type=Path, default=None, help="image dataset dir: also probe real pushing frames")
    parser.add_argument("--dataset-frames", type=int, default=None, help="frames sampled from --dataset (default: all)")
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"Running Encoder Test ({args.model}) on camera '{VISION_CAMERA}' with Green Goal Disk on {device}")

    model = load_model()
    set_a, set_a_meta, set_b, set_b_block, set_b_goal, set_b_ee, set_b_vis, set_c = build_test_sets(
        model, n_probe=args.n_probe
    )
    print(f"Set B: block at least half visible in {100.0 * np.mean(set_b_vis >= 0.5):.0f}% of scenes")

    configs = [
        ("crop + 16x16", VISION_CROP, None),
        ("crop + 8x8", VISION_CROP, 8),
        ("full + 16x16", None, None),
        ("full + 8x8", None, 8),
    ]

    encoder = DinoEncoder(model_name=args.model, pool_grid=None, device=device)

    print(
        f"\n{'Config':<14s} | {'Tok':>4s} | {'Spear':>6s} | {'d10/d5':>6s} | "
        f"{'BlkRMSE':>7s} | {'BlkVis':>7s} | {'BlkMed':>7s} | {'GoalRMS':>7s} | {'EERMSE':>7s} | "
        f"{'Arm/Blk':>7s} | {'ms/img':>6s}"
    )
    print("-" * 118)

    results = {}
    for label, crop, pool_grid in configs:
        encoder.pool_grid = pool_grid
        res = evaluate_config(
            encoder, crop, set_a, set_a_meta, set_b, set_b_block, set_b_goal, set_b_ee, set_b_vis, set_c
        )
        results[label] = res
        print(
            f"{label:<14s} | {res['n_tokens']:4d} | {res['spearman']:6.3f} | "
            f"{res['ratio_10_5']:6.2f} | {res['block_rmse']:5.2f}cm | "
            f"{res['block_rmse_visible']:5.2f}cm | {res['block_median']:5.2f}cm | "
            f"{res['goal_rmse']:5.2f}cm | {res['ee_rmse']:5.2f}cm | "
            f"{res['arm_ratio']:6.2f}x | {res['ms_per_img']:6.1f}"
        )
    print("BlkVis = block RMSE on scenes where at least half of the block is visible; BlkMed = median block error")

    plot_results(results, set_b[0], args.plot)
    print(f"\nSaved encoder test plot: {args.plot}")

    if args.dataset is not None:
        print(f"\nBlock probe on real pushing frames from {args.dataset} (crop, split by episode):")
        for grid, (rmse, med, axis_rmse, n_tr, n_te) in probe_dataset_frames(
            encoder, args.dataset, args.dataset_frames
        ).items():
            print(
                f"  {grid:>5s} | RMSE {rmse:5.2f} cm | median {med:5.2f} cm | "
                f"x {axis_rmse[0]:5.2f} cm | y {axis_rmse[1]:5.2f} cm | {n_tr} train / {n_te} test frames"
            )


if __name__ == "__main__":
    main()
