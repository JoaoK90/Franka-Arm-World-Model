"""Evaluate the trained MLP World Model on held-out test episodes.

Reports:
    - 1-step block & gripper errors (mm), split by contact vs. non-contact
    - Multi-step autoregressive rollout errors (cm) at k = 1, 3, 5, 10 steps
    - Direct comparison against the copy baseline (predict delta = 0)
    - Visual plot of 6 test rollouts (real vs. imagined) saved to renders/mlp_rollouts.png

Usage:
    python scripts/eval/eval_mlp.py
    python scripts/eval/eval_mlp.py --ckpt checkpoints/mlp_pos5000_e100.pt
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.device import get_device
from models.mlp_wm import MLPWorldModel, episode_to_arrays
from sim.config import DATA_DIR, RENDERS_DIR, X_RANGE, Y_RANGE


def plot_sample_rollouts(model, test_episodes, device, out_path, horizon=10, n_samples=6):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Prefer episodes where the block actually moves during the rollout window
    candidates = []
    for name, states, actions in test_episodes:
        if len(actions) < horizon:
            continue
        best_start = 0
        best_shift = -1.0
        for start in range(0, len(actions) - horizon + 1, 3):
            shift = float(np.linalg.norm(states[start + horizon, 2:4] - states[start, 2:4]))
            if shift > best_shift:
                best_shift = shift
                best_start = start
        candidates.append((best_shift, name, states, actions, best_start))

    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen = candidates[:n_samples]

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (shift, name, states, actions, start) in zip(axes.flat, chosen):
        s_true = states[start : start + horizon + 1]
        a_seq = actions[start : start + horizon]

        with torch.no_grad():
            s0 = torch.from_numpy(s_true[0:1]).to(device)
            a_t = torch.from_numpy(a_seq[None]).to(device)
            s_pred = model.rollout(s0, a_t)[0].cpu().numpy()

        # Plot gripper and block trajectories
        ax.plot(s_true[:, 0], s_true[:, 1], "o--", color="gray", alpha=0.6, markersize=3, label="gripper true")
        ax.plot(s_pred[:, 0], s_pred[:, 1], ":", color="black", alpha=0.6, label="gripper pred")
        ax.plot(s_true[:, 2], s_true[:, 3], "o-", color="#d62728", linewidth=2, markersize=4, label="block true")
        ax.plot(s_pred[:, 2], s_pred[:, 3], "s--", color="#1f77b4", linewidth=2, markersize=4, label="block pred")
        ax.scatter([s_true[0, 2]], [s_true[0, 3]], color="green", s=60, zorder=5, label="start")

        final_err_cm = 100.0 * np.linalg.norm(s_pred[-1, 2:4] - s_true[-1, 2:4])
        ax.set_title(f"{name} (t={start}..{start+horizon})\nshift={100*shift:.1f} cm | err={final_err_cm:.2f} cm")
        ax.set_xlim(X_RANGE[0] - 0.02, X_RANGE[1] + 0.02)
        ax.set_ylim(Y_RANGE[0] - 0.02, Y_RANGE[1] + 0.02)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained MLP World Model.")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "mlp_pos5000_e100.pt")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "pos_dataset")
    parser.add_argument("--plot", type=Path, default=RENDERS_DIR / "mlp_rollouts.png")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    device = get_device(args.device)
    model, meta = MLPWorldModel.load_checkpoint(args.ckpt, device=device)
    test_names = meta.get("test_episodes", [])
    if not test_names:
        raise ValueError("Checkpoint metadata does not contain test_episodes.")

    test_episodes = []
    for name in test_names:
        ep = np.load(args.data / name)
        states, actions = episode_to_arrays(ep)
        test_episodes.append((name, states, actions))

    print(f"=== MLP World Model Evaluation ({len(test_episodes)} held-out test episodes) ===")
    print(f"Checkpoint: {args.ckpt} (best epoch {meta.get('best_epoch')})")

    # 1-step detailed metrics (contact vs. non-contact)
    s_list, a_list, ns_list = [], [], []
    for _, states, actions in test_episodes:
        s_list.append(states[:-1])
        a_list.append(actions)
        ns_list.append(states[1:])
    s_all = torch.from_numpy(np.concatenate(s_list, axis=0)).to(device)
    a_all = torch.from_numpy(np.concatenate(a_list, axis=0)).to(device)
    ns_all = torch.from_numpy(np.concatenate(ns_list, axis=0)).to(device)

    with torch.no_grad():
        pred_1 = model.predict_next(s_all, a_all)

    block_err_1 = torch.linalg.norm(pred_1[:, 2:4] - ns_all[:, 2:4], dim=-1).cpu().numpy()
    copy_err_1 = torch.linalg.norm(s_all[:, 2:4] - ns_all[:, 2:4], dim=-1).cpu().numpy()
    ee_err_1 = torch.linalg.norm(pred_1[:, 0:2] - ns_all[:, 0:2], dim=-1).cpu().numpy()
    contact_mask = copy_err_1 > 1e-3

    print("\n--- 1-Step Errors (mm) ---")
    print(f"Gripper XY error:    mean={1000 * ee_err_1.mean():.2f} mm")
    print(
        f"Block XY (all):      model={1000 * block_err_1.mean():.2f} mm  |  "
        f"copy baseline={1000 * copy_err_1.mean():.2f} mm"
    )
    print(
        f"Block XY (contact):  model={1000 * block_err_1[contact_mask].mean():.2f} mm  |  "
        f"copy baseline={1000 * copy_err_1[contact_mask].mean():.2f} mm  "
        f"({100 * contact_mask.mean():.1f}% of steps)"
    )
    print(
        f"Block XY (no-cont.): model={1000 * block_err_1[~contact_mask].mean():.2f} mm  |  "
        f"copy baseline={1000 * copy_err_1[~contact_mask].mean():.2f} mm"
    )

    # Multi-step autoregressive rollout errors at k = 1, 3, 5, 10
    print("\n--- Multi-Step Rollout Block XY Error (cm) ---")
    print(f"{'Horizon':>8s} | {'Model mean':>11s} | {'Model p90':>10s} | {'Copy mean':>10s} | {'Gripper mean':>12s}")
    print("-" * 64)

    for k in (1, 3, 5, 10):
        s0_list, a_win_list, sk_list = [], [], []
        for _, states, actions in test_episodes:
            if len(actions) < k:
                continue
            for start in range(len(actions) - k + 1):
                s0_list.append(states[start])
                a_win_list.append(actions[start : start + k])
                sk_list.append(states[start + k])

        s0_t = torch.from_numpy(np.asarray(s0_list, dtype=np.float32)).to(device)
        a_t = torch.from_numpy(np.asarray(a_win_list, dtype=np.float32)).to(device)
        sk_t = torch.from_numpy(np.asarray(sk_list, dtype=np.float32)).to(device)

        with torch.no_grad():
            pred_traj = model.rollout(s0_t, a_t)
            pred_k = pred_traj[:, -1, :]

        b_err = torch.linalg.norm(pred_k[:, 2:4] - sk_t[:, 2:4], dim=-1).cpu().numpy()
        c_err = torch.linalg.norm(s0_t[:, 2:4] - sk_t[:, 2:4], dim=-1).cpu().numpy()
        e_err = torch.linalg.norm(pred_k[:, 0:2] - sk_t[:, 0:2], dim=-1).cpu().numpy()

        print(
            f"{k:4d} stp | {100 * b_err.mean():8.2f} cm | {100 * np.percentile(b_err, 90):7.2f} cm | "
            f"{100 * c_err.mean():7.2f} cm | {100 * e_err.mean():9.2f} cm"
        )

    plot_sample_rollouts(model, test_episodes, device, args.plot, horizon=10, n_samples=6)
    print(f"\nSaved rollout visualization: {args.plot}")


if __name__ == "__main__":
    main()
