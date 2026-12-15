"""Collect the image pushing dataset: position fields + one cropped frame per camera and step.

Uses the same policy and seeds as collect_positions.py, so ep_i here replays ep_i of the
position dataset exactly (rendering does not touch the physics), with extra arrays
`images_<camera>`: (T + 1, 224, 224, 3) uint8 for every camera in sim.config.DATASET_CAMERAS.

Usage:
    python scripts/data/collect_images.py --episodes 50 --out data/img_pilot
    python scripts/data/collect_images.py --episodes 1000
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from sim.camera import CameraRig
from sim.config import (
    ACTION_DT,
    BLOCK_INIT_X,
    BLOCK_INIT_Y,
    CAM_HEIGHT,
    CAM_WIDTH,
    DATA_DIR,
    DATASET_CAMERAS,
    IMG_SIZE,
    MAX_STEP,
    MOVE_FRAC,
    N_ACTIONS,
    PUSH_PROB,
    TIP_Z,
    X_RANGE,
    Y_RANGE,
)
from sim.policy import run_episode
from sim.robot import load_model

_WORKER = {}


def _init_worker(cameras):
    _WORKER["model"] = load_model()
    _WORKER["rig"] = CameraRig(_WORKER["model"], cameras={name: DATASET_CAMERAS[name] for name in cameras})


def _collect_one(task):
    ep_idx, seed, n_actions, push_prob, out_dir = task
    ep = run_episode(
        _WORKER["model"],
        seed=seed,
        n_actions=n_actions,
        push_prob=push_prob,
        frame_fn=_WORKER["rig"].capture,
    )
    np.savez_compressed(Path(out_dir) / f"ep_{ep_idx:04d}.npz", **ep)
    block_deltas = np.linalg.norm(np.diff(ep["block_pos"], axis=0), axis=1)
    return ep_idx, len(ep["actions"]), int(np.sum(block_deltas > 1e-3))


def main():
    parser = argparse.ArgumentParser(description="Collect the image pushing dataset.")
    parser.add_argument("--episodes", type=int, default=1000, help="number of episodes")
    parser.add_argument("--n-actions", type=int, default=N_ACTIONS, help="max actions per episode")
    parser.add_argument("--push-prob", type=float, default=PUSH_PROB, help="scripted push ratio")
    parser.add_argument("--start-seed", type=int, default=0, help="first episode seed (0 = same as pos_dataset)")
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=list(DATASET_CAMERAS),
        choices=list(DATASET_CAMERAS),
        help="cameras to record",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="number of parallel worker processes",
    )
    parser.add_argument("--out", type=Path, default=DATA_DIR / "img_dataset_5k", help="output directory")
    args = parser.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (i, args.start_seed + i, args.n_actions, args.push_prob, str(out_dir))
        for i in range(args.episodes)
    ]

    t0 = time.perf_counter()
    total_steps = 0
    total_contacts = 0
    done = 0

    def record(n_steps, n_contacts):
        nonlocal total_steps, total_contacts, done
        total_steps += n_steps
        total_contacts += n_contacts
        done += 1
        if done % 25 == 0 or done == args.episodes:
            elapsed = time.perf_counter() - t0
            eta = elapsed / done * (args.episodes - done)
            print(
                f"  {done:4d}/{args.episodes} episodes | {total_steps:6d} transitions | "
                f"contact {100.0 * total_contacts / max(1, total_steps):4.1f}% | "
                f"{elapsed:6.1f}s (ETA {eta:5.0f}s)"
            )

    print(
        f"Collecting {args.episodes} episodes with cameras {args.cameras} "
        f"into {out_dir} (workers={args.workers})..."
    )

    if args.workers <= 1:
        _init_worker(args.cameras)
        for task in tasks:
            _, n_steps, n_contacts = _collect_one(task)
            record(n_steps, n_contacts)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker, initargs=(args.cameras,)
        ) as pool:
            futures = [pool.submit(_collect_one, task) for task in tasks]
            for fut in as_completed(futures):
                _, n_steps, n_contacts = fut.result()
                record(n_steps, n_contacts)

    elapsed = time.perf_counter() - t0
    size_gb = sum(p.stat().st_size for p in out_dir.glob("ep_*.npz")) / 1e9
    meta = {
        "n_episodes": args.episodes,
        "total_transitions": total_steps,
        "frames_per_camera": total_steps + args.episodes,
        "contact_rate": total_contacts / max(1, total_steps),
        "n_actions_max": args.n_actions,
        "start_seed": args.start_seed,
        "push_prob": args.push_prob,
        "cameras": {
            name: {"crop_y0_y1_x0_x1": list(DATASET_CAMERAS[name]), "render_wh": [CAM_WIDTH, CAM_HEIGHT]}
            for name in args.cameras
        },
        "img_size": IMG_SIZE,
        "preprocessing": (
            "crop of the 640x480 render, bilinear resize with half-pixel centers "
            "(sim.camera.crop_resize, same sampling as torch interpolate align_corners=False); "
            "images are already cropped, so use DinoEncoder.encode_images(images, crop=None)"
        ),
        "conventions": {
            "x_range": list(X_RANGE),
            "y_range": list(Y_RANGE),
            "block_init_x": list(BLOCK_INIT_X),
            "block_init_y": list(BLOCK_INIT_Y),
            "tip_z": TIP_Z,
            "max_step": MAX_STEP,
            "action_dt": ACTION_DT,
            "move_frac": MOVE_FRAC,
            "gravcomp": True,
        },
        "fields": {
            "ee_pos": "(T+1, 3) float32 measured tip position (x, y, z) in meters",
            "ee_target": "(T+1, 2) float32 commanded tip target (x, y) in meters",
            "block_pos": "(T+1, 2) float32 red_block center (x, y) in meters",
            "block_yaw": "(T+1,) float32 red_block yaw in radians",
            "qpos_arm": "(T+1, 7) float32 arm joint angles in radians",
            "actions": "(T, 2) float32 clipped action: ee_target[t+1] - ee_target[t]",
            "images_<camera>": f"(T+1, {IMG_SIZE}, {IMG_SIZE}, 3) uint8 RGB; frame t shows state t",
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"\nDone in {elapsed:.1f}s! Saved {args.episodes} episodes ({total_steps} transitions, "
        f"{100.0 * meta['contact_rate']:.1f}% contact, {size_gb:.2f} GB) to {out_dir}"
    )


if __name__ == "__main__":
    main()
