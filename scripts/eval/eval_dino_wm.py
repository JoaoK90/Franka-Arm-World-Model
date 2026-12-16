"""Evaluate the DINO-WM token predictor against the MLP world model on the same test episodes.

Block position error after K open-loop steps (true actions), from every start frame of the test episodes:
    DINO-WM     block probe applied to the predicted tokens
    probe floor block probe applied to the real future tokens (the probe's own error)
    predictor   distance between the probe's readings of predicted and real tokens (predictor alone)
    MLP         frozen position MLP rolled out from the true state
    copy        block assumed not to move
The probe (encoder test's ConvProbe) is trained on the training episodes' real tokens. Results are also
reported on starts where the block moves at least 5 mm within the horizon, and on starts where it stays
still (< 1 mm): there the predictor column is block motion the model imagines without contact, which a
planner can exploit.

Usage:
    python scripts/eval/eval_dino_wm.py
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
import numpy as np
import torch

from models.device import amp_dtype, get_device
from models.dino_wm import TokenPredictor, history_window
from models.mlp_wm import MLPWorldModel
from scripts.eval.encoder_test import fit_conv_probe
from scripts.train.train_dino_wm import load_token_dataset, take
from sim.config import DATA_DIR, RENDERS_DIR, repo_path

HORIZONS = (1, 3, 5, 10)


def test_starts(frames, horizon, history):
    """History indices/validity, future action indices and target frame index for every test start."""
    out = {"idx": [], "valid": [], "fut": [], "target": [], "cur": []}
    for start, length, s in zip(frames["ep_start"], frames["ep_len"], frames["ep_split"]):
        if s != "test":
            continue
        for t in range(length - horizon):
            i, v = history_window(start, t, history)
            out["idx"].append(i)
            out["valid"].append(v)
            out["fut"].append(start + t + np.arange(horizon))
            out["target"].append(start + t + horizon)
            out["cur"].append(start + t)
    return {k: np.array(v) for k, v in out.items()}


@torch.no_grad()
def dino_rollout(model, tokens, actions, st, device, batch_size=256, ee=None):
    """`ee` (all frames' gripper (x, y), on `device`) is used by proprio models only."""
    preds = []
    for i in range(0, len(st["idx"]), batch_size):
        idx = torch.from_numpy(st["idx"][i : i + batch_size]).to(device)
        valid = torch.from_numpy(st["valid"][i : i + batch_size]).to(device)
        fut = torch.from_numpy(st["fut"][i : i + batch_size]).to(device)
        z_hist = model.normalize(take(tokens, idx, device))
        a_hist = (actions[idx] * valid[..., None])[:, :-1]
        p_hist = ee[idx] if getattr(model, "use_proprio", False) else None
        with torch.autocast("cuda", dtype=amp_dtype(device), enabled=device.type == "cuda"):
            z = model.rollout(z_hist, a_hist, actions[fut], p_hist)[:, -1]
        preds.append(model.denormalize(z.float()).half().cpu())
    return torch.cat(preds)


@torch.no_grad()
def mlp_rollout(mlp, frames, st, device):
    yaw = frames["block_yaw"]
    states = np.concatenate([frames["ee_xy"], frames["block_xy"], np.cos(yaw)[:, None], np.sin(yaw)[:, None]], 1)
    s0 = torch.from_numpy(states[st["cur"]].astype(np.float32)).to(device)
    a = torch.from_numpy(frames["actions"][st["fut"]].astype(np.float32)).to(device)
    return mlp.rollout(s0, a)[:, -1, 2:4].cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Evaluate DINO-WM vs. the MLP world model.")
    parser.add_argument("--data", type=Path, default=None, help="default: the dataset the checkpoint was trained on")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "dino_wm_final_a.pt")
    parser.add_argument("--mlp", type=Path, default=ROOT / "checkpoints" / "mlp_pos5000_e100.pt")
    parser.add_argument("--probe-frames", type=int, default=26000, help="training frames for the block probe")
    parser.add_argument("--plot", type=Path, default=RENDERS_DIR / "dino_wm_eval.png")
    parser.add_argument("--json", type=Path, default=None, help="also save the error tables here")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    device = get_device(args.device)
    model, meta = TokenPredictor.load_checkpoint(args.ckpt, device=device)
    if args.data is None:  # the training dataset, looked up under data/ when trained on another machine
        trained_on = Path(meta.get("data_dir", DATA_DIR / "token_dataset_5k"))
        args.data = trained_on if trained_on.exists() else DATA_DIR / Path(str(trained_on).replace("\\", "/")).name
    tokens_np, frames = load_token_dataset(args.data)
    tokens = torch.from_numpy(np.ascontiguousarray(tokens_np))  # stays in RAM; batches go to the GPU
    actions = torch.from_numpy(frames["actions"]).to(device)
    mlp, mlp_meta = MLPWorldModel.load_checkpoint(args.mlp, device=device)

    test_names = [str(n) for n, s in zip(frames["ep_name"], frames["ep_split"]) if s == "test"]
    unseen_by_mlp = set(test_names) <= set(mlp_meta.get("test_episodes", []))
    print(f"=== DINO-WM evaluation: {len(test_names)} test episodes "
          f"({'all held out by the MLP too' if unseen_by_mlp else 'WARNING: some were MLP training episodes'}) ===")
    print(f"DINO-WM: {args.ckpt.name} (best epoch {meta.get('best_epoch')}, history {model.history}) | "
          f"MLP: {args.mlp.name}")

    # Roll out every horizon, then probe all token sets in one go.
    starts = {k: test_starts(frames, k, model.history) for k in HORIZONS}
    ee = torch.from_numpy(frames["ee_xy"].astype(np.float32)).to(device)
    pred_sets = {k: dino_rollout(model, tokens, actions, starts[k], device, ee=ee) for k in HORIZONS}
    true_sets = {k: tokens[torch.from_numpy(starts[k]["target"])] for k in HORIZONS}

    split = frames["ep_split"]
    is_train = np.concatenate([np.full(n, s == "train") for n, s in zip(frames["ep_len"], split)])
    tr = np.where(is_train)[0]
    if len(tr) > args.probe_frames:  # same probe budget whatever the dataset size
        tr = np.sort(np.random.default_rng(0).choice(tr, args.probe_frames, replace=False))
    probe_in = torch.cat([*true_sets.values(), *pred_sets.values()])
    probe_y = np.concatenate([frames["block_xy"][starts[k]["target"]] for k in HORIZONS] * 2)
    print(f"Training block probe on {len(tr)} real training frames, applying it to {len(probe_in)} token sets ...")
    _, probe_out = fit_conv_probe(tokens_np[tr], frames["block_xy"][tr], probe_in, probe_y, device=device)

    rows, off = {}, 0
    n_per = [len(starts[k]["target"]) for k in HORIZONS]
    true_read = {}
    for k, n in zip(HORIZONS, n_per):
        true_read[k] = probe_out[off : off + n]
        off += n
    pred_read = {}
    for k, n in zip(HORIZONS, n_per):
        pred_read[k] = probe_out[off : off + n]
        off += n

    def cm(a, b):
        return 100.0 * np.linalg.norm(a - b, axis=1)

    for k in HORIZONS:
        st = starts[k]
        y = frames["block_xy"][st["target"]]
        y0 = frames["block_xy"][st["cur"]]
        moving = np.linalg.norm(y - y0, axis=1) >= 0.005
        z_true = model.normalize(true_sets[k].to(device))
        z_pred = model.normalize(pred_sets[k].to(device))
        z_copy = model.normalize(tokens[torch.from_numpy(st["cur"])].to(device))
        rows[k] = {
            "dino": cm(pred_read[k], y), "floor": cm(true_read[k], y), "predictor": cm(pred_read[k], true_read[k]),
            "mlp": cm(mlp_rollout(mlp, frames, st, device), y), "copy": cm(y0, y), "moving": moving,
            "still": np.linalg.norm(y - y0, axis=1) < 0.001,
            "lat_model": ((z_pred - z_true) ** 2).mean().item(), "lat_copy": ((z_copy - z_true) ** 2).mean().item(),
        }

    for title, sel in (("all starts", None), ("block moves >= 5 mm within the horizon", "moving"),
                       ("block still (< 1 mm) within the horizon", "still")):
        print(f"\n--- Block XY error after K steps, mean cm ({title}) ---")
        print(f"{'K':>3s} | {'DINO-WM':>8s} | {'probe floor':>11s} | {'predictor':>9s} | {'MLP':>6s} | "
              f"{'copy':>6s} | {'n':>5s}")
        print("-" * 66)
        for k in HORIZONS:
            r = rows[k]
            m = r[sel] if sel else np.ones(len(r["dino"]), bool)
            print(f"{k:3d} | {r['dino'][m].mean():8.2f} | {r['floor'][m].mean():11.2f} | "
                  f"{r['predictor'][m].mean():9.2f} | {r['mlp'][m].mean():6.2f} | {r['copy'][m].mean():6.2f} | "
                  f"{m.sum():5d}")

    print("\n--- Token error after K steps (MSE on z-scored tokens) ---")
    for k in HORIZONS:
        r = rows[k]
        print(f"{k:3d} | DINO-WM {r['lat_model']:.4f} | copy {r['lat_copy']:.4f} | "
              f"ratio {r['lat_model'] / r['lat_copy']:.2f}")

    if args.json is not None:
        tables = {}
        for sel in ("all", "moving", "still"):
            tables[sel] = {}
            for k in HORIZONS:
                r = rows[k]
                m = r[sel] if sel != "all" else np.ones(len(r["dino"]), bool)
                tables[sel][str(k)] = {key: float(r[key][m].mean()) if m.any() else None
                                       for key in ("dino", "floor", "predictor", "mlp", "copy")}
                tables[sel][str(k)]["n"] = int(m.sum())
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "checkpoint": repo_path(args.ckpt), "data": repo_path(args.data), "history": model.history,
            "proprio": bool(getattr(model, "use_proprio", False)), "test_episodes": len(test_names),
            "block_error_cm": tables,
            "token_mse": {str(k): {"model": rows[k]["lat_model"], "copy": rows[k]["lat_copy"]} for k in HORIZONS},
        }, indent=2))
        print(f"Saved JSON: {args.json}")

    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, sel, title in ((axes[0], None, "all starts"), (axes[1], "moving", "block moving (>= 5 mm)")):
        for key, label, style in (("dino", "DINO-WM (probe on prediction)", "o-"), ("floor", "probe floor", "s--"),
                                  ("predictor", "predictor alone", "^-"), ("mlp", "MLP (positions)", "d-"),
                                  ("copy", "copy (block static)", "x:")):
            vals = [rows[k][key][rows[k]["moving"]].mean() if sel else rows[k][key].mean() for k in HORIZONS]
            ax.plot(HORIZONS, vals, style, label=label)
        ax.set_xticks(HORIZONS)
        ax.set_xlabel("steps ahead")
        ax.set_ylabel("block error (cm)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=150)
    print(f"\nSaved plot: {args.plot}")


if __name__ == "__main__":
    main()
