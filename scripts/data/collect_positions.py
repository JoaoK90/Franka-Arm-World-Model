"""Collect a position-only pushing dataset (states + clipped actions) in .npz format.

Usage:
    python scripts/data/collect_positions.py --episodes 200
    python scripts/data/collect_positions.py --episodes 1000 --workers 4 --out data/pos_dataset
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

from sim.config import (
    ACTION_DT,
    BLOCK_INIT_X,
    BLOCK_INIT_Y,
    DATA_DIR,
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

_WORKER_MODEL = None


def _init_worker():
    global _WORKER_MODEL
    _WORKER_MODEL = load_model()


def _collect_one(task):
    ep_idx, seed, n_actions, push_prob, out_dir = task
    ep = run_episode(
        _WORKER_MODEL,
        seed=seed,
        n_actions=n_actions,
        push_prob=push_prob,
    )
    out_path = Path(out_dir) / f"ep_{ep_idx:04d}.npz"
    np.savez_compressed(out_path, **ep)
    block_deltas = np.linalg.norm(np.diff(ep["block_pos"], axis=0), axis=1)
    return ep_idx, len(ep["actions"]), int(np.sum(block_deltas > 1e-3))


def main():
    parser = argparse.ArgumentParser(description="Collect position pushing dataset.")
    parser.add_argument("--episodes", type=int, default=200, help="number of episodes")
    parser.add_argument("--n-actions", type=int, default=N_ACTIONS, help="max actions per episode")
    parser.add_argument("--push-prob", type=float, default=PUSH_PROB, help="scripted push ratio")
    parser.add_argument("--start-seed", type=int, default=0, help="first episode seed")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="number of parallel worker processes",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DATA_DIR / "pos_dataset",
        help="output directory",
    )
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
            contact_pct = 100.0 * total_contacts / max(1, total_steps)
            print(
                f"  {done:4d}/{args.episodes} episodes | "
                f"{total_steps:6d} transitions | "
                f"contact {contact_pct:4.1f}% | {elapsed:.1f}s"
            )

    print(f"Collecting {args.episodes} episodes into {out_dir} (workers={args.workers})...")

    if args.workers <= 1:
        _init_worker()
        for task in tasks:
            _, n_steps, n_contacts = _collect_one(task)
            record(n_steps, n_contacts)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            futures = [pool.submit(_collect_one, task) for task in tasks]
            for fut in as_completed(futures):
                _, n_steps, n_contacts = fut.result()
                record(n_steps, n_contacts)

    elapsed = time.perf_counter() - t0
    meta = {
        "n_episodes": args.episodes,
        "total_transitions": total_steps,
        "contact_rate": total_contacts / max(1, total_steps),
        "n_actions_max": args.n_actions,
        "start_seed": args.start_seed,
        "push_prob": args.push_prob,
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
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"\nDone in {elapsed:.1f}s! Saved {args.episodes} episodes "
        f"({total_steps} transitions, {100.0 * meta['contact_rate']:.1f}% contact) to {out_dir}"
    )


if __name__ == "__main__":
    main()
