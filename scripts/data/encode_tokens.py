"""Encode the image dataset once into frozen DINOv2 tokens for the DINO-WM predictor.

Writes to --out:
    tokens.npy   (N_frames, G*G, 384) float16, all episodes back to back
    frames.npz   per frame: actions (zero after an episode's last frame), ee_xy, block_xy, block_yaw;
                 per episode: ep_name, ep_start, ep_len, ep_split (train / val / test, same split as the MLP);
                 token_mean / token_std per channel over training frames
    info.json    encoder, grid, source and split

Usage:
    python scripts/data/encode_tokens.py
    python scripts/data/encode_tokens.py --pool 0 --out data/token_dataset_16
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.dino_encoder import DinoEncoder
from scripts.train.train_mlp import split_episodes
from sim.config import DATA_DIR, VISION_CAMERA, repo_path


def mlp_split(pos_dir, seed=0):
    """Map episode file name -> split, exactly as the MLP split the position dataset."""
    names = sorted(p.name for p in Path(pos_dir).glob("ep_*.npz"))
    if not names:
        raise FileNotFoundError(f"No ep_*.npz files found in {pos_dir}")
    train, val, test = split_episodes(names, seed=seed)
    return {**{n: "train" for n in train}, **{n: "val" for n in val}, **{n: "test" for n in test}}


def main():
    parser = argparse.ArgumentParser(description="Encode image episodes into frozen DINOv2 tokens.")
    parser.add_argument("--images", type=Path, default=DATA_DIR / "img_dataset_5k")
    parser.add_argument("--pos", type=Path, default=DATA_DIR / "pos_dataset", help="dataset that defines the split")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "token_dataset_5k")
    parser.add_argument("--model", type=str, default="dinov2_vits14")
    parser.add_argument("--pool", type=int, default=8, help="token grid (8 -> 8x8); 0 = full 16x16")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    t0 = time.time()
    split_of = mlp_split(args.pos, args.split_seed)
    encoder = DinoEncoder(model_name=args.model, pool_grid=args.pool or None, device=args.device)

    tokens, actions, ee_xy, block_xy, block_yaw = [], [], [], [], []
    names, starts, lengths, splits = [], [], [], []
    tok_sum, tok_sq, n_train = 0.0, 0.0, 0
    n = 0
    for path in sorted(args.images.glob("ep_*.npz")):
        with np.load(path) as ep:
            imgs = ep[f"images_{VISION_CAMERA}"]
            act = ep["actions"].astype(np.float32)
            ee = ep["ee_pos"][:, :2].astype(np.float32)
            blk = ep["block_pos"].astype(np.float32)
            yaw = ep["block_yaw"].astype(np.float32)
        # Stored frames are already cropped and resized, so no crop here.
        tok = encoder.encode_images(imgs, crop=None).half().numpy()  # (T+1, G*G, D)
        split = split_of[path.name]

        tokens.append(tok)
        actions.append(np.vstack([act, np.zeros((1, 2), np.float32)]))  # no action after the last frame
        ee_xy.append(ee)
        block_xy.append(blk)
        block_yaw.append(yaw)
        names.append(path.name)
        starts.append(n)
        lengths.append(len(tok))
        splits.append(split)
        n += len(tok)

        if split == "train":
            t64 = tok.astype(np.float64).reshape(-1, tok.shape[-1])
            tok_sum = tok_sum + t64.sum(axis=0)
            tok_sq = tok_sq + (t64 ** 2).sum(axis=0)
            n_train += len(t64)

    mean = tok_sum / n_train
    std = np.sqrt(np.maximum(tok_sq / n_train - mean ** 2, 1e-12))

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "tokens.npy", np.concatenate(tokens))
    np.savez(
        args.out / "frames.npz",
        actions=np.concatenate(actions),
        ee_xy=np.concatenate(ee_xy),
        block_xy=np.concatenate(block_xy),
        block_yaw=np.concatenate(block_yaw),
        ep_name=np.array(names),
        ep_start=np.array(starts),
        ep_len=np.array(lengths),
        ep_split=np.array(splits),
        token_mean=mean.astype(np.float32),
        token_std=std.astype(np.float32),
    )
    counts = {s: splits.count(s) for s in ("train", "val", "test")}
    info = {
        "encoder": args.model,
        "grid": args.pool or 16,
        "tokens_shape": [n, *tokens[0].shape[1:]],
        "dtype": "float16",
        "camera": VISION_CAMERA,
        "preprocessing": "stored dataset frames (already cropped and resized), encoded with crop=None",
        "source": repo_path(args.images),
        "split_from": repo_path(args.pos),
        "split_seed": args.split_seed,
        "episodes_per_split": counts,
    }
    (args.out / "info.json").write_text(json.dumps(info, indent=2))
    print(f"{n} frames from {len(names)} episodes -> {args.out} | split {counts} | {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
