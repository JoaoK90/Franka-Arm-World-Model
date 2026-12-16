"""Train the token probe that reads [ee_x, ee_y, block_x, block_y] out of DINOv2 tokens.

Trained on the real tokens of the training episodes (encode_tokens.py's split, the one every model
uses). Visual MPC's probe costs read positions out of imagined tokens with it, and DINO-WM training
can use it for its probe-space loss. The test error is the probe's own error floor. The error on
frames where the gripper is far (> 10 cm) from the block shows whether the probe reads the block
itself or guesses it from the arm.

`--extra-data` adds the training episodes of more token datasets (e.g. free-motion data); each
dataset's test split is reported on its own.

Usage:
    python scripts/train/train_probe.py
    python scripts/train/train_probe.py --data data/token_dataset --extra-data data/token_dataset_free
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from models.device import get_device
from models.probe import save_probe, train_conv_probe
from scripts.train.train_dino_wm import load_token_dataset
from sim.config import DATA_DIR, repo_path

TARGETS = ["ee_x", "ee_y", "block_x", "block_y"]  # = the first four entries of the 6D state
FAR_GAP = 0.10  # gripper-to-block distance (m) above which a frame counts as "gripper far"


def split_frames(frames, split):
    """Indices of every frame of the episodes in `split`."""
    return np.concatenate([np.arange(start, start + length) for start, length, s
                           in zip(frames["ep_start"], frames["ep_len"], frames["ep_split"]) if s == split])


def positions(frames, idx):
    return np.concatenate([frames["ee_xy"][idx], frames["block_xy"][idx]], axis=1).astype(np.float32)


def rmse(errors):
    return float(np.sqrt(np.mean(errors ** 2))) if len(errors) else float("nan")


def evaluate_probe(probe, tokens, true):
    """Probe errors in cm on `tokens` (N, G*G, D), overall and with the gripper far from the block."""
    pred = probe.predict(tokens).cpu().numpy()
    ee_err = 100.0 * np.linalg.norm(pred[:, 0:2] - true[:, 0:2], axis=1)
    block_err = 100.0 * np.linalg.norm(pred[:, 2:4] - true[:, 2:4], axis=1)
    far = np.linalg.norm(true[:, 0:2] - true[:, 2:4], axis=1) > FAR_GAP
    return {
        "ee_rmse_cm": rmse(ee_err),
        "block_rmse_cm": rmse(block_err),
        "block_median_cm": float(np.median(block_err)),
        "block_rmse_far_cm": rmse(block_err[far]),
        "far_fraction": float(far.mean()),
    }


def print_report(title, r):
    print(f"\n{title}:")
    print(f"  Gripper: RMSE {r['ee_rmse_cm']:.2f} cm")
    print(f"  Block:   RMSE {r['block_rmse_cm']:.2f} cm | median {r['block_median_cm']:.2f} cm")
    print(f"  Block, gripper > {100 * FAR_GAP:.0f} cm away ({100 * r['far_fraction']:.0f}% of frames): "
          f"RMSE {r['block_rmse_far_cm']:.2f} cm")


def main():
    parser = argparse.ArgumentParser(description="Train the (ee, block) position probe on DINOv2 tokens.")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "token_dataset_5k",
                        help="main token dataset: its test split is the reported test set")
    parser.add_argument("--extra-data", type=Path, nargs="*", default=[],
                        help="extra token datasets whose training episodes are added")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "token_probe.pt")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0,
                        help="probe init and batch order (the split is fixed by encode_tokens.py)")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    device = get_device(args.device)
    datasets = [(d, *load_token_dataset(d)) for d in [args.data, *args.extra_data]]
    train_idx = [split_frames(frames, "train") for _, _, frames in datasets]
    train_tokens = np.concatenate([tokens[idx] for (_, tokens, _), idx in zip(datasets, train_idx)])
    train_y = np.concatenate([positions(frames, idx) for (_, _, frames), idx in zip(datasets, train_idx)])

    print(f"Training probe on {len(train_tokens)} frames ({device})")
    probe = train_conv_probe(train_tokens, train_y, device=device, steps=args.steps, batch_size=args.batch_size,
                             seed=args.seed)
    del train_tokens

    reports = {}
    for data_dir, tokens, frames in datasets:
        idx = split_frames(frames, "test")
        reports[repo_path(data_dir)] = evaluate_probe(probe, tokens[idx], positions(frames, idx))
        n_test = int(np.sum(frames["ep_split"] == "test"))
        print_report(f"Test errors, {data_dir.name} ({n_test} held-out episodes)", reports[repo_path(data_dir)])

    main_frames = datasets[0][2]
    info = json.loads((args.data / "info.json").read_text())
    save_probe(args.out, probe, meta={
        "targets": TARGETS,
        "camera": info.get("camera"),
        "encoder": info.get("encoder"),
        "grid": info.get("grid"),
        "split_from": repo_path(info.get("split_from")),
        "data_dir": repo_path(args.data),
        "extra_data_dirs": [repo_path(d) for d in args.extra_data],
        "test_episodes": [str(n) for n, s in zip(main_frames["ep_name"], main_frames["ep_split"]) if s == "test"],
        **reports[repo_path(args.data)],  # the main dataset's errors
        "test_reports": reports,
    })
    print(f"\nSaved probe: {args.out}")


if __name__ == "__main__":
    main()
