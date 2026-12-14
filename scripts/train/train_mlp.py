"""Train the position-based MLP World Model on collected .npz episodes.

Splits train / val / test strictly by episode to avoid temporal data leakage,
predicts state deltas (with 1-step + multi-step rollout loss), saves the best
checkpoint, and plots the training/validation loss curves.

Usage:
    python scripts/train/train_mlp.py
    python scripts/train/train_mlp.py --epochs 100 --rollout-steps 3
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
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.device import get_device
from models.mlp_wm import MLPWorldModel, episode_to_arrays
from sim.config import DATA_DIR, RENDERS_DIR


def load_episodes(data_dir):
    files = sorted(Path(data_dir).glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"No ep_*.npz files found in {data_dir}")
    episodes = []
    for path in files:
        ep = np.load(path)
        states, actions = episode_to_arrays(ep)
        episodes.append((path.name, states, actions))
    return episodes


def split_episodes(episodes, seed=0, val_frac=0.075, test_frac=0.075):
    """Split episode list reproducibly into train / val / test."""
    rng = np.random.default_rng(seed=seed)
    indices = rng.permutation(len(episodes))
    n_test = max(1, round(test_frac * len(episodes)))
    n_val = max(1, round(val_frac * len(episodes)))
    test_idx = sorted(indices[:n_test].tolist())
    val_idx = sorted(indices[n_test : n_test + n_val].tolist())
    train_idx = sorted(indices[n_test + n_val :].tolist())
    return (
        [episodes[i] for i in train_idx],
        [episodes[i] for i in val_idx],
        [episodes[i] for i in test_idx],
    )


def build_window_dataset(episodes, window):
    """Build contiguous rollout windows of length `window`: states (N, W+1, 6), actions (N, W, 2)."""
    s_windows = []
    a_windows = []
    for _, states, actions in episodes:
        t_len = len(actions)
        if t_len < window:
            continue
        for start in range(t_len - window + 1):
            s_windows.append(states[start : start + window + 1])
            a_windows.append(actions[start : start + window])
    return (
        torch.from_numpy(np.asarray(s_windows, dtype=np.float32)),
        torch.from_numpy(np.asarray(a_windows, dtype=np.float32)),
    )


def build_1step_tensors(episodes):
    s_list, a_list, ns_list = [], [], []
    for _, states, actions in episodes:
        s_list.append(states[:-1])
        a_list.append(actions)
        ns_list.append(states[1:])
    return (
        torch.from_numpy(np.concatenate(s_list, axis=0)),
        torch.from_numpy(np.concatenate(a_list, axis=0)),
        torch.from_numpy(np.concatenate(ns_list, axis=0)),
    )


def compute_window_loss(model, s_win, a_win, rollout_weight=0.5):
    """Combined 1-step normalized delta MSE + multi-step rollout state MSE."""
    # 1-step normalized delta loss (teacher forcing across all steps in window)
    s_in = s_win[:, :-1, :]
    s_next_true = s_win[:, 1:, :]
    delta_true_norm = (s_next_true - s_in - model.out_mean) / model.out_std
    delta_pred_norm = model.predict_delta_norm(s_in, a_win)
    loss_1step = F.mse_loss(delta_pred_norm, delta_true_norm)

    # Multi-step autoregressive rollout loss (normalized by out_std for balanced scale)
    pred_traj = model.rollout(s_win[:, 0, :], a_win)
    rollout_err = (pred_traj[:, 1:, :] - s_win[:, 1:, :]) / model.out_std
    loss_rollout = (rollout_err ** 2).mean()

    total = loss_1step + rollout_weight * loss_rollout
    return total, loss_1step.item(), loss_rollout.item()


def plot_losses(history, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_total"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_1step"], label="train 1-step")
    axes[0].plot(epochs, history["val_1step"], label="val 1-step")
    axes[0].set_title("1-Step Normalized Delta MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_rollout"], label="train rollout")
    axes[1].plot(epochs, history["val_rollout"], label="val rollout")
    axes[1].set_title("Multi-Step Rollout MSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train position-based MLP World Model.")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "pos_dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "mlp_wm.pt")
    parser.add_argument("--plot", type=Path, default=RENDERS_DIR / "mlp_loss.png")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--rollout-steps", type=int, default=3)
    parser.add_argument("--rollout-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)
    print(f"Training MLPWorldModel on {device}")

    episodes = load_episodes(args.data)
    train_eps, val_eps, test_eps = split_episodes(episodes, seed=args.seed)
    print(f"Episode split: train={len(train_eps)}, val={len(val_eps)}, test={len(test_eps)}")

    train_s, train_a = build_window_dataset(train_eps, args.rollout_steps)
    val_s, val_a = build_window_dataset(val_eps, args.rollout_steps)
    print(f"Windows (H={args.rollout_steps}): train={len(train_s)}, val={len(val_s)}")

    model = MLPWorldModel(hidden_dim=args.hidden_dim, num_layers=args.num_layers).to(device)
    s1, a1, ns1 = build_1step_tensors(train_eps)
    model.set_normalizer(s1.to(device), a1.to(device), ns1.to(device))

    train_loader = DataLoader(TensorDataset(train_s, train_a), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_s, val_a), batch_size=512, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {
        "train_total": [], "train_1step": [], "train_rollout": [],
        "val_total": [], "val_1step": [], "val_rollout": [],
    }
    best_val = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_tot = tr_1 = tr_r = n_tr = 0.0
        for s_batch, a_batch in train_loader:
            s_batch = s_batch.to(device)
            a_batch = a_batch.to(device)
            optimizer.zero_grad()
            loss, l1, lr_val = compute_window_loss(model, s_batch, a_batch, args.rollout_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bs = len(s_batch)
            tr_tot += loss.item() * bs
            tr_1 += l1 * bs
            tr_r += lr_val * bs
            n_tr += bs
        scheduler.step()

        model.eval()
        va_tot = va_1 = va_r = n_va = 0.0
        with torch.no_grad():
            for s_batch, a_batch in val_loader:
                s_batch = s_batch.to(device)
                a_batch = a_batch.to(device)
                loss, l1, lr_val = compute_window_loss(model, s_batch, a_batch, args.rollout_weight)
                bs = len(s_batch)
                va_tot += loss.item() * bs
                va_1 += l1 * bs
                va_r += lr_val * bs
                n_va += bs

        history["train_total"].append(tr_tot / n_tr)
        history["train_1step"].append(tr_1 / n_tr)
        history["train_rollout"].append(tr_r / n_tr)
        history["val_total"].append(va_tot / n_va)
        history["val_1step"].append(va_1 / n_va)
        history["val_rollout"].append(va_r / n_va)

        if history["val_total"][-1] < best_val:
            best_val = history["val_total"][-1]
            model.save_checkpoint(
                args.out,
                extra_meta={
                    "data_dir": str(args.data),
                    "split_seed": args.seed,
                    "val_episodes": [name for name, _, _ in val_eps],
                    "test_episodes": [name for name, _, _ in test_eps],
                    "best_epoch": epoch,
                    "best_val_loss": best_val,
                },
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"train 1-step={history['train_1step'][-1]:.4f} roll={history['train_rollout'][-1]:.4f} | "
                f"val 1-step={history['val_1step'][-1]:.4f} roll={history['val_rollout'][-1]:.4f}"
            )

    elapsed = time.perf_counter() - t0
    plot_losses(history, args.plot)
    print(f"\nDone in {elapsed:.1f}s! Best val loss={best_val:.4f}")
    print(f"Saved checkpoint: {args.out}")
    print(f"Saved loss plot:  {args.plot}")


if __name__ == "__main__":
    main()
