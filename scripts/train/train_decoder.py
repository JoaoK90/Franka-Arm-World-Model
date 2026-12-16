"""Train the token decoder (models/decoder.py): DINOv2 tokens -> the camera frame they came from.

Pairs every frame of an image dataset with its row of the token dataset encoded from it
(scripts/data/encode_tokens.py), on the training episodes of the token dataset's split; the
validation episodes give the reported PSNR. The decoder only serves to look at imagined frames
(scripts/demos/visualize_imagination.py); world-model training and planning never use it.

Usage:
    python scripts/train/train_decoder.py --tokens data/token_dataset_free2k --images data/img_dataset_free2k
    python scripts/train/train_decoder.py --train-episodes 300 --steps 2000      # quick look
"""
import argparse
import math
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

from models.decoder import TokenDecoder, psnr, resize_frames
from models.device import get_device
from scripts.train.train_dino_wm import load_token_dataset
from sim.config import DATA_DIR, RENDERS_DIR, VISION_CAMERA, repo_path


def load_pairs(tokens_np, frames, images_dir, split, n_episodes, size):
    """Tokens (N, G*G, D) fp16 and frames (N, 3, size, size) uint8 of the first `n_episodes` of `split`."""
    tok, img = [], []
    picked = [i for i, s in enumerate(frames["ep_split"]) if s == split][:n_episodes]
    for i in picked:
        name = str(frames["ep_name"][i])
        path = Path(images_dir) / (name if name.endswith(".npz") else f"{name}.npz")
        start, length = int(frames["ep_start"][i]), int(frames["ep_len"][i])
        with np.load(path) as ep:
            images = ep[f"images_{VISION_CAMERA}"]
        if len(images) != length:
            raise ValueError(f"{path.name}: {len(images)} frames, but {length} token rows")
        tok.append(torch.from_numpy(np.ascontiguousarray(tokens_np[start : start + length])))
        img.append(resize_frames(images, size))
    return torch.cat(tok), torch.cat(img), len(picked)


@torch.no_grad()
def evaluate(decoder, tokens, images, device, batch_size=256):
    decoder.eval()
    scores, l1 = [], []
    for i in range(0, len(tokens), batch_size):
        pred = decoder(tokens[i : i + batch_size].to(device))
        target = images[i : i + batch_size].to(device).float() / 255.0
        scores.append(psnr(pred, target).cpu())
        l1.append((pred - target).abs().flatten(1).mean(dim=1).cpu())
    decoder.train()
    return float(torch.cat(scores).mean()), float(torch.cat(l1).mean())


def main():
    parser = argparse.ArgumentParser(description="Train the token decoder (tokens -> camera frame).")
    parser.add_argument("--tokens", type=Path, default=DATA_DIR / "token_dataset_5k", help="token dataset")
    parser.add_argument("--images", type=Path, default=DATA_DIR / "img_dataset_5k",
                        help="the image dataset the token dataset was encoded from")
    parser.add_argument("--train-episodes", type=int, default=1200)
    parser.add_argument("--val-episodes", type=int, default=60)
    parser.add_argument("--size", type=int, default=128, help="decoded image size (the token grid times a power of 2)")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "token_decoder.pt")
    parser.add_argument("--plot", type=Path, default=RENDERS_DIR / "token_decoder.png")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device(args.device)
    tokens_np, frames = load_token_dataset(args.tokens)
    t0 = time.time()
    tr_tok, tr_img, n_tr = load_pairs(tokens_np, frames, args.images, "train", args.train_episodes, args.size)
    va_tok, va_img, n_va = load_pairs(tokens_np, frames, args.images, "val", args.val_episodes, args.size)
    print(f"Pairs: train {len(tr_tok)} frames ({n_tr} episodes), val {len(va_tok)} frames ({n_va} episodes), "
          f"{args.size}x{args.size} | loaded in {time.time() - t0:.0f} s")

    decoder = TokenDecoder(n_tokens=tr_tok.shape[1], token_dim=tr_tok.shape[2], out_size=args.size).to(device)
    decoder.set_normalizer(frames["token_mean"], frames["token_std"])
    n_params = sum(p.numel() for p in decoder.parameters())
    print(f"TokenDecoder: {n_params / 1e6:.2f}M parameters ({device})")

    opt = torch.optim.AdamW(decoder.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = min(500, args.steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s / args.steps, 1))))
    gen = torch.Generator().manual_seed(args.seed)
    t_train, run = time.time(), 0.0
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(tr_tok), (args.batch_size,), generator=gen)
        target = tr_img[idx].to(device).float() / 255.0
        pred = decoder(tr_tok[idx].to(device))
        loss = F.l1_loss(pred, target) + F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        if step % 1000 == 0 or step == args.steps:
            val_psnr, val_l1 = evaluate(decoder, va_tok, va_img, device)
            rate = step / (time.time() - t_train)
            print(f"  step {step}/{args.steps} | loss {run / min(step, 1000):.4f} | val PSNR {val_psnr:.2f} dB, "
                  f"L1 {val_l1:.4f} | {rate:.1f} it/s", flush=True)
            run = 0.0

    val_psnr, val_l1 = evaluate(decoder, va_tok, va_img, device)
    decoder.save_checkpoint(args.out, meta={
        "tokens": repo_path(args.tokens), "images": repo_path(args.images), "train_episodes": n_tr, "val_episodes": n_va,
        "steps": args.steps, "val_psnr_db": val_psnr, "val_l1": val_l1,
    })
    print(f"\nVal PSNR {val_psnr:.2f} dB, L1 {val_l1:.4f} -> {args.out}")

    show = torch.linspace(0, len(va_tok) - 1, 8).long()
    decoded = decoder.decode(va_tok[show])
    real = va_img[show].permute(0, 2, 3, 1).numpy()
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
    for j in range(8):
        for row, (img, name) in enumerate(((real[j], "camera"), (decoded[j], "decoded"))):
            axes[row, j].imshow(img)
            axes[row, j].axis("off")
            if j == 0:
                axes[row, j].set_title(name, fontsize=10, loc="left")
    fig.suptitle(f"Token decoder on validation frames: {val_psnr:.1f} dB PSNR")
    fig.tight_layout()
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=110)
    print(f"Saved plot: {args.plot}")


if __name__ == "__main__":
    main()
