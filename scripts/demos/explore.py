"""Run a single exploration episode (mixed pushing and random walk).

Usage:
    python scripts/demos/explore.py               (opens a window, seed 0)
    python scripts/demos/explore.py --headless    (no window, prints metrics)
    python scripts/demos/explore.py --seed 42     (different random episode)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from sim.config import N_ACTIONS, TIP_Z
from sim.policy import run_episode
from sim.robot import load_model, set_workspace_bounds_visible


def main():
    parser = argparse.ArgumentParser(description="Run one exploration episode.")
    parser.add_argument("--headless", action="store_true", help="run without viewer")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--n-actions", type=int, default=N_ACTIONS, help="max actions")
    args = parser.parse_args()

    model = load_model()
    if not args.headless:
        set_workspace_bounds_visible(model, visible=True)
    ep = run_episode(
        model,
        seed=args.seed,
        n_actions=args.n_actions,
        show_viewer=not args.headless,
        verbose=True,
    )
    if ep is None:
        return

    n_steps = len(ep["actions"])
    target_3d = np.column_stack([ep["ee_target"][1:], np.full(n_steps, TIP_Z)])
    tip_errs = np.linalg.norm(ep["ee_pos"][1:] - target_3d, axis=1)
    block_deltas = np.linalg.norm(np.diff(ep["block_pos"], axis=0), axis=1)
    contact_steps = int(np.sum(block_deltas > 1e-3))
    moved = float(np.linalg.norm(ep["block_pos"][-1] - ep["block_pos"][0]))

    print(f"\ntip error: mean {1000 * np.mean(tip_errs):.1f} mm, max {1000 * np.max(tip_errs):.1f} mm")
    print(
        f"red_block moved {100 * moved:.1f} cm "
        f"({contact_steps}/{n_steps} steps with contact = {100 * contact_steps / max(1, n_steps):.0f}%)"
    )


if __name__ == "__main__":
    main()
