"""Train the DINO-WM token predictor on pre-encoded DINOv2 tokens (see scripts/data/encode_tokens.py).

Every transition of every training episode is one sample: the history ending at frame t (padded at the
episode start) with its actions, and the next frame at every real history position (teacher forcing).
The loss is MSE on z-scored tokens.

With --rollout-steps K > 1, each sample is also rolled out on the model's own predictions for frames
t+2 .. t+K, and the mean MSE of those steps is added with weight --rollout-weight (the same recipe as the
position MLP). The best epoch on the validation episodes (same total loss) is saved, plus a checkpoint
every --save-every epochs; the oldest periodic checkpoints are deleted when the disk runs low.

--extra-data adds the train/val episodes of more token datasets (e.g. free-motion data, where the
gripper often moves far from the block). Test episodes and the token normalization still come from
--data alone.

--probe adds a probe-space loss: a frozen token probe (scripts/train/train_probe.py) reads (ee, block)
positions out of the predicted next frame and rollout frames, and they are compared with its reading of
the real frames (no position labels). Token MSE is dominated by the arm, which covers many tokens; the
block covers one or two, and this loss weights the error by what visual MPC's probe cost reads.

--proprio also feeds the model the measured gripper (x, y) of every frame (proprioception, recorded in
the datasets as ee_xy); in rollout steps the future frames' recorded positions are used.

Tokens stay on the GPU when they fit comfortably, otherwise in RAM with one batch copied at a time.

Usage:
    python scripts/train/train_dino_wm.py
    python scripts/train/train_dino_wm.py --rollout-steps 3 --epochs 40 --data data/token_dataset_5k
    python scripts/train/train_dino_wm.py --extra-data data/token_dataset_free --probe checkpoints/token_probe.pt
"""
import argparse
import json
import math
import shutil
import subprocess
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

from models.device import amp_dtype, get_device
from models.dino_wm import TokenPredictor, history_window
from models.probe import load_probe
from sim.config import DATA_DIR, RENDERS_DIR, repo_path


def load_token_dataset(data_dir):
    frames = dict(np.load(Path(data_dir) / "frames.npz"))
    tokens = np.load(Path(data_dir) / "tokens.npy", mmap_mode="r")
    return tokens, frames


def add_extra_datasets(tokens, frames, extra_dirs):
    """Append the episodes of more token datasets; their test episodes are kept out ("extra_test")."""
    if not extra_dirs:
        return tokens, frames
    all_tokens, merged = [tokens], {k: [v] for k, v in frames.items() if k not in ("token_mean", "token_std")}
    offset = len(tokens)
    for d in extra_dirs:
        tok, fr = load_token_dataset(d)
        all_tokens.append(tok)
        for k in merged:
            v = fr[k]
            if k == "ep_start":
                v = v + offset
            elif k == "ep_split":
                v = np.where(v == "test", "extra_test", v)
            elif k == "ep_name":  # names repeat across datasets
                v = np.array([f"{Path(d).name}/{n}" for n in v])
            merged[k].append(v)
        offset += len(tok)
    out = {k: np.concatenate(v) for k, v in merged.items()}
    out["token_mean"], out["token_std"] = frames["token_mean"], frames["token_std"]
    return np.concatenate(all_tokens), out


def build_windows(frames, split, history, rollout_steps=1):
    """Windows for every transition of the episodes in `split`.

    Returns history frames (W, H), history validity (W, H), future frames t+1 .. t+K (W, K) clipped to
    the episode end, and future validity (W, K).
    """
    idx, valid, fut, fut_valid = [], [], [], []
    for start, length, s in zip(frames["ep_start"], frames["ep_len"], frames["ep_split"]):
        if s != split:
            continue
        for t in range(length - 1):
            i, v = history_window(start, t, history)
            f = t + 1 + np.arange(rollout_steps)
            idx.append(i)
            valid.append(v)
            fut.append(start + np.minimum(f, length - 1))
            fut_valid.append(f <= length - 1)
    return tuple(torch.from_numpy(np.array(x)) for x in (idx, valid, fut, fut_valid))


def take(tokens, ix, device):
    """Gather frames from tokens (on GPU or in RAM) and return them on `device`."""
    return tokens[ix.to(tokens.device)].to(device, non_blocking=True)


def batch_loss(model, tokens, actions, batch, device, rollout_weight=0.5, probe=None, probe_weight=0.0, ee=None):
    """Returns total loss, teacher-forcing loss, next-frame loss, copy baseline, rollout loss, probe-space loss.

    `ee` (all frames' gripper (x, y), on `device`) is given for proprio models only.
    """
    idx, valid, fut, fut_valid = batch
    valid = valid.to(device)
    z = model.normalize(take(tokens, idx, device))
    target = model.normalize(take(tokens, idx + 1, device))
    a = actions[idx.to(device)] * valid[..., None]
    p = ee[idx.to(device)] if ee is not None else None  # padded history frames repeat the first frame's position
    pred = model(z, a, p)
    per_pos = ((pred - target) ** 2).mean(dim=(-1, -2))  # (B, H)
    tf_loss = (per_pos * valid).sum() / valid.sum()
    copy_last = ((z[:, -1] - target[:, -1]) ** 2).mean()

    preds, targets, weights = [pred[:, -1]], [target[:, -1]], [torch.ones(len(pred), device=device)]
    roll = torch.zeros((), device=device)
    n_roll = fut.shape[1] - 1
    if n_roll > 0:
        fut_d, fv = fut.to(device), fut_valid.to(device).float()
        tgt = model.normalize(take(tokens, fut[:, 1:], device))  # frames t+2 .. t+K
        z_h, a_h, p_h, nxt = z, a, p, pred[:, -1]
        for k in range(1, n_roll + 1):
            z_h = torch.cat([z_h[:, 1:], nxt[:, None]], dim=1)
            a_h = torch.cat([a_h[:, 1:], actions[fut_d[:, k - 1]][:, None]], dim=1)  # action from frame t+k
            if p_h is not None:
                p_h = torch.cat([p_h[:, 1:], ee[fut_d[:, k - 1]][:, None]], dim=1)  # gripper at frame t+k
            nxt = model(z_h, a_h, p_h)[:, -1]
            err = ((nxt - tgt[:, k - 1]) ** 2).mean(dim=(-1, -2))
            roll = roll + (err * fv[:, k]).sum() / fv[:, k].sum().clamp(min=1.0)
            preds.append(nxt)
            targets.append(tgt[:, k - 1])
            weights.append(fv[:, k])
        roll = roll / n_roll
    loss = tf_loss + rollout_weight * roll

    probe_loss = torch.zeros((), device=device)
    if probe is not None:  # in the probe's normalized units (std of each position over its training data)
        read = probe(model.denormalize(torch.cat(preds)))
        with torch.no_grad():
            read_true = probe(model.denormalize(torch.cat(targets)))
        w = torch.cat(weights)
        probe_loss = (((read - read_true) ** 2).mean(dim=-1) * w).sum() / w.sum()
        loss = loss + probe_weight * probe_loss
    return loss, tf_loss, per_pos[:, -1].mean(), copy_last, roll, probe_loss


@torch.no_grad()
def evaluate(model, tokens, actions, windows, device, rollout_weight, probe=None, probe_weight=0.0, batch_size=256,
             ee=None):
    model.eval()
    tot = np.zeros(6)
    n = len(windows[0])
    for i in range(0, n, batch_size):
        batch = tuple(w[i : i + batch_size] for w in windows)
        with torch.autocast("cuda", dtype=amp_dtype(device), enabled=device.type == "cuda"):
            out = batch_loss(model, tokens, actions, batch, device, rollout_weight, probe, probe_weight, ee)
        tot += np.array([o.item() for o in out]) * len(batch[0])
    model.train()
    return tot / n


def gpu_temperature():
    """GPU temperature in deg C from nvidia-smi, or None when unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return float(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def cool_down(max_temp, resume_margin=8.0):
    """Pause while the GPU is at or above `max_temp`, until it is `resume_margin` degrees cooler."""
    temp = gpu_temperature()
    if temp is None or temp < max_temp:
        return 0.0
    t0 = time.time()
    print(f"  GPU at {temp:.0f} C (limit {max_temp:.0f} C): pausing to cool down", flush=True)
    while temp is not None and temp > max_temp - resume_margin:
        time.sleep(15)
        temp = gpu_temperature()
    print(f"  resumed at {temp} C after {time.time() - t0:.0f} s", flush=True)
    return time.time() - t0


def save_periodic(model, out, epoch, meta, min_free_gb):
    """Save a periodic checkpoint, deleting the oldest periodic ones while free disk is below the limit."""
    old = sorted(out.parent.glob(f"{out.stem}_e*.pt"))
    while old and shutil.disk_usage(out.parent).free < min_free_gb * 1e9:
        print(f"  low disk: deleting {old[0].name}", flush=True)
        old.pop(0).unlink()
    path = out.with_name(f"{out.stem}_e{epoch:03d}.pt")
    model.save_checkpoint(path, extra_meta=meta)
    return path


def main():
    parser = argparse.ArgumentParser(description="Train the DINO-WM token predictor.")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "token_dataset_5k")
    parser.add_argument("--extra-data", type=Path, nargs="*", default=[],
                        help="more token datasets whose train/val episodes are added (e.g. data/token_dataset_free)")
    parser.add_argument("--probe", type=Path, default=None, help="frozen token probe for the probe-space loss")
    parser.add_argument("--probe-weight", type=float, default=10.0, help="weight of the probe-space loss")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "dino_wm.pt")
    parser.add_argument("--init", type=Path, default=None, help="start from this checkpoint's weights")
    parser.add_argument("--start-epoch", type=int, default=1,
                        help="resume: first epoch to run; the learning-rate schedule continues from there")
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--proprio", action="store_true",
                        help="also give the model the measured gripper position of every frame")
    parser.add_argument("--rollout-steps", type=int, default=1, help="1 = teacher forcing only")
    parser.add_argument("--rollout-weight", type=float, default=0.5)
    parser.add_argument("--save-every", type=int, default=5, help="periodic checkpoint every N epochs")
    parser.add_argument("--min-free-gb", type=float, default=5.0, help="delete old periodic checkpoints below this")
    parser.add_argument("--log-every", type=int, default=500, help="progress line every N steps")
    parser.add_argument("--max-gpu-temp", type=float, default=83.0, help="pause training at this GPU temperature; 0 = off")
    parser.add_argument("--temp-check-every", type=int, default=100, help="check the GPU temperature every N steps")
    parser.add_argument("--tokens-on", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", type=Path, default=RENDERS_DIR / "dino_wm_loss.png")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)
    info = json.loads((args.data / "info.json").read_text())
    tokens_np, frames = add_extra_datasets(*load_token_dataset(args.data), args.extra_data)

    t0 = time.time()
    on_gpu = device.type == "cuda" and (
        args.tokens_on == "gpu"
        or (args.tokens_on == "auto" and tokens_np.nbytes < 0.35 * torch.cuda.get_device_properties(0).total_memory)
    )
    tokens = torch.from_numpy(np.ascontiguousarray(tokens_np))  # fp16, all frames
    if on_gpu:
        tokens = tokens.to(device)
    actions = torch.from_numpy(frames["actions"]).to(device)
    ee = torch.from_numpy(frames["ee_xy"].astype(np.float32)).to(device) if args.proprio else None
    train_w = build_windows(frames, "train", args.history, args.rollout_steps)
    val_w = build_windows(frames, "val", args.history, args.rollout_steps)
    n_train = len(train_w[0])
    print(f"Tokens {tuple(tokens.shape)} ({tokens_np.nbytes / 1e9:.1f} GB) in {'GPU' if on_gpu else 'RAM'} "
          f"({time.time() - t0:.0f} s) | windows: train={n_train}, val={len(val_w[0])} | "
          f"encoder {info['encoder']} {info['grid']}x{info['grid']}")

    model = TokenPredictor(n_tokens=tokens.shape[1], token_dim=tokens.shape[2], history=args.history,
                           d_model=args.d_model, depth=args.depth, heads=args.heads, dropout=args.dropout,
                           proprio=args.proprio).to(device)
    model.set_normalizer(frames["token_mean"], frames["token_std"])
    init_meta = {}
    if args.init:
        payload = torch.load(args.init, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        init_meta = payload.get("meta", {})
        print(f"Initialized from {args.init} (epoch {init_meta.get('epoch')})")
    probe = None
    if args.probe:
        probe, _ = load_probe(args.probe, device=device)
        probe.requires_grad_(False)
        print(f"Probe-space loss: {args.probe} (weight {args.probe_weight})")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TokenPredictor: {n_params / 1e6:.1f}M parameters, history {args.history}, "
          f"rollout steps {args.rollout_steps} (weight {args.rollout_weight})"
          + (", gripper position as input" if args.proprio else ""))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    offset = (args.start_epoch - 1) * steps_per_epoch

    def lr_factor(s):
        s += offset
        return min(1.0, (s + 1) / args.warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(s / total_steps, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    use_amp = device.type == "cuda"
    autocast_dtype = amp_dtype(device) if use_amp else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and autocast_dtype == torch.float16)
    names = frames["ep_name"]
    base_meta = {
        "data_dir": repo_path(args.data), "encoder": info["encoder"], "grid": info["grid"],
        "rollout_steps": args.rollout_steps, "rollout_weight": args.rollout_weight, "proprio": args.proprio,
        "extra_data_dirs": [repo_path(d) for d in args.extra_data],
        "probe_loss": repo_path(args.probe) if probe is not None else None,
        "probe_weight": args.probe_weight if probe is not None else 0.0,
        "test_episodes": [str(n) for n, s in zip(names, frames["ep_split"]) if s == "test"],
        "args": {k: repo_path(v) if isinstance(v, Path) else str(v) for k, v in vars(args).items()},
    }

    history = {k: [] for k in ("train", "val", "val_tf", "val_last", "val_copy", "val_roll", "val_probe")}
    best_val, best_epoch, step = float("inf"), -1, offset
    if args.start_epoch > 1 and "val_loss" in init_meta:  # keep the resumed run's best unless beaten
        best_val, best_epoch = init_meta.get("best_val_loss", init_meta["val_loss"]), init_meta.get("epoch")
    t_train = time.time()
    for epoch in range(args.start_epoch, args.epochs + 1):
        te = time.time()
        perm = torch.randperm(n_train)
        run, run_tf, run_roll, n_run = 0.0, 0.0, 0.0, 0
        for i in range(0, n_train, args.batch_size):
            b = perm[i : i + args.batch_size]
            batch = tuple(w[b] for w in train_w)
            with torch.autocast("cuda", dtype=autocast_dtype, enabled=use_amp):
                loss, tf_loss, _, _, roll, _ = batch_loss(model, tokens, actions, batch, device, args.rollout_weight,
                                                          probe, args.probe_weight, ee)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run += loss.item() * len(b)
            run_tf += tf_loss.item() * len(b)
            run_roll += roll.item() * len(b)
            n_run += len(b)
            if args.max_gpu_temp and device.type == "cuda" and step % args.temp_check_every == 0:
                t_train += cool_down(args.max_gpu_temp)
            if args.log_every and step % args.log_every == 0:
                rate = (step - offset) / (time.time() - t_train)
                print(f"  step {step}/{total_steps} | loss {run / n_run:.4f} (tf {run_tf / n_run:.4f}, "
                      f"rollout {run_roll / n_run:.4f}) | lr {sched.get_last_lr()[0]:.2e} | "
                      f"{rate:.1f} it/s | ETA {(total_steps - step) / rate / 3600:.1f} h | GPU {gpu_temperature()} C", flush=True)
        train_loss = run / n_run
        val = evaluate(model, tokens, actions, val_w, device, args.rollout_weight, probe, args.probe_weight, ee=ee)
        for k, v in zip(history, (train_loss, *val)):
            history[k].append(v)
        val_loss, val_tf, val_last, val_copy, val_roll, val_probe = val

        meta = {**base_meta, "epoch": epoch, "val_loss": val_loss, "val_copy_loss": val_copy}
        improved = val_loss < best_val
        if improved:
            best_val, best_epoch = val_loss, epoch
            model.save_checkpoint(args.out, extra_meta={**meta, "best_epoch": epoch, "best_val_loss": val_loss})
        if args.save_every and epoch % args.save_every == 0:
            save_periodic(model, args.out, epoch, meta, args.min_free_gb)
        print(f"Epoch {epoch:3d}/{args.epochs} | train {train_loss:.4f} | val {val_loss:.4f} "
              f"(next frame {val_last:.4f}, copy {val_copy:.4f}, rollout {val_roll:.4f}"
              f"{f', probe {val_probe:.4f}' if probe is not None else ''}) | "
              f"{(time.time() - te) / 60:4.1f} min{'  *' if improved else ''}", flush=True)

    print(f"\nBest epoch {best_epoch}: val loss {best_val:.4f} -> {args.out}")
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ep = np.arange(args.start_epoch, args.epochs + 1)
    ax.plot(ep, history["train"], label="train (total)")
    ax.plot(ep, history["val"], label="val (total)")
    ax.plot(ep, history["val_last"], label="val next frame")
    if args.rollout_steps > 1:
        ax.plot(ep, history["val_roll"], label=f"val rollout (steps 2-{args.rollout_steps})")
    ax.plot(ep, history["val_copy"], "--", color="gray", label="val copy baseline (next frame)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE on z-scored tokens")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.plot, dpi=150)
    print(f"Saved loss curves: {args.plot}")


if __name__ == "__main__":
    main()
