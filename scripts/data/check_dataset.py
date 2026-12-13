"""Validate a collected position dataset: contacts, coverage, actions, and tracking error.

Usage:
    python scripts/data/check_dataset.py
    python scripts/data/check_dataset.py --dir data/pos_dataset
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from sim.config import DATA_DIR


def print_ascii_heatmap(points_xy, x_range, y_range, title, bins=8):
    """Print an 8x8 ASCII occupancy heatmap of (x, y) positions inside the workspace."""
    hist, x_edges, y_edges = np.histogram2d(
        points_xy[:, 0],
        points_xy[:, 1],
        bins=bins,
        range=[x_range, y_range],
    )
    max_val = max(1.0, float(hist.max()))
    chars = " .:-=+*#@"

    print(f"\n{title} (rows = x [{x_range[0]:.2f}..{x_range[1]:.2f}], cols = y [{y_range[0]:.2f}..{y_range[1]:.2f}]):")
    print("         " + "".join(f"{(y_edges[j] + y_edges[j + 1]) / 2:+6.2f}" for j in range(bins)))
    for i in range(bins):
        xc = (x_edges[i] + x_edges[i + 1]) / 2
        row_cells = []
        for j in range(bins):
            count = int(hist[i, j])
            idx = int(round((count / max_val) * (len(chars) - 1))) if count > 0 else 0
            row_cells.append(f"  {chars[idx]}{count:3d}")
        print(f"x={xc:4.2f} |" + "".join(row_cells))

    filled = int(np.sum(hist > 0))
    print(f"Occupied cells: {filled}/{bins * bins} ({100.0 * filled / (bins * bins):.0f}%)")
    return filled / (bins * bins)


def main():
    parser = argparse.ArgumentParser(description="Check position dataset quality.")
    parser.add_argument("--dir", type=Path, default=DATA_DIR / "pos_dataset", help="dataset dir")
    args = parser.parse_args()

    meta_path = args.dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found in {args.dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    conv = meta["conventions"]
    x_range = tuple(conv["x_range"])
    y_range = tuple(conv["y_range"])
    tip_z = float(conv["tip_z"])
    max_step = float(conv["max_step"])

    files = sorted(args.dir.glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"No ep_*.npz files found in {args.dir}")

    lengths = []
    all_actions = []
    all_block_xy = []
    all_ee_xy = []
    all_ee_z = []
    all_tip_err_xy = []
    all_block_deltas = []
    ep_displacements = []
    max_action_mismatch = 0.0

    for path in files:
        ep = np.load(path)
        ee_pos = ep["ee_pos"]
        ee_target = ep["ee_target"]
        block_pos = ep["block_pos"]
        actions = ep["actions"]

        lengths.append(len(actions))
        all_actions.append(actions)
        all_block_xy.append(block_pos)
        all_ee_xy.append(ee_pos[:, :2])
        all_ee_z.append(ee_pos[:, 2])

        all_tip_err_xy.append(np.linalg.norm(ee_pos[1:, :2] - ee_target[1:], axis=1))
        all_block_deltas.append(np.linalg.norm(np.diff(block_pos, axis=0), axis=1))
        ep_displacements.append(float(np.linalg.norm(block_pos[-1] - block_pos[0])))

        mismatch = float(np.max(np.abs((ee_target[1:] - ee_target[:-1]) - actions)))
        max_action_mismatch = max(max_action_mismatch, mismatch)

    actions_cat = np.concatenate(all_actions, axis=0)
    block_xy_cat = np.concatenate(all_block_xy, axis=0)
    ee_xy_cat = np.concatenate(all_ee_xy, axis=0)
    ee_z_cat = np.concatenate(all_ee_z, axis=0)
    tip_err_cat = np.concatenate(all_tip_err_xy, axis=0)
    block_deltas_cat = np.concatenate(all_block_deltas, axis=0)

    contact_rate = float(np.mean(block_deltas_cat > 1e-3))
    z_err_mm = 1000.0 * np.abs(ee_z_cat - tip_z)

    print(f"=== Dataset Summary: {args.dir} ===")
    print(f"Episodes:           {len(files)}")
    print(f"Total transitions:  {len(actions_cat)}")
    print(f"Episode length:     min={min(lengths)}, mean={np.mean(lengths):.1f}, max={max(lengths)}")
    print(f"Contact rate (>1mm):{100.0 * contact_rate:.1f}%  (target: 30-50%)")
    print(
        f"Block net shift/ep: mean={100 * np.mean(ep_displacements):.1f} cm, "
        f"max={100 * np.max(ep_displacements):.1f} cm"
    )
    print(
        f"Actions dx range:   [{100 * actions_cat[:, 0].min():+.2f}, {100 * actions_cat[:, 0].max():+.2f}] cm "
        f"(limit ±{100 * max_step:.2f} cm)"
    )
    print(
        f"Actions dy range:   [{100 * actions_cat[:, 1].min():+.2f}, {100 * actions_cat[:, 1].max():+.2f}] cm "
        f"(limit ±{100 * max_step:.2f} cm)"
    )
    print(f"Action consistency: max |(ee_target[t+1]-ee_target[t]) - a_t| = {max_action_mismatch:.2e} m")
    print(
        f"Tip XY error:       mean={1000 * np.mean(tip_err_cat):.2f} mm, "
        f"p95={1000 * np.percentile(tip_err_cat, 95):.2f} mm, "
        f"max={1000 * np.max(tip_err_cat):.2f} mm"
    )
    print(
        f"Tip Z height:       mean={1000 * np.mean(ee_z_cat):.2f} mm "
        f"(target {1000 * tip_z:.1f} mm, max |err|={np.max(z_err_mm):.2f} mm)"
    )

    block_cov = print_ascii_heatmap(block_xy_cat, x_range, y_range, "Block (x, y) coverage", bins=8)
    ee_cov = print_ascii_heatmap(ee_xy_cat, x_range, y_range, "Gripper (x, y) coverage", bins=8)

    print("\n=== Checklist ===")
    checks = [
        ("Contact rate in 25-60%", 0.25 <= contact_rate <= 0.60),
        ("Action consistency < 1e-5 m", max_action_mismatch < 1e-5),
        ("Mean tip XY error < 3.0 mm", float(np.mean(tip_err_cat)) < 0.003),
        ("Mean tip Z error < 3.0 mm", float(np.mean(z_err_mm)) < 3.0),
        ("Block workspace coverage >= 70%", block_cov >= 0.70),
        ("Gripper workspace coverage >= 85%", ee_cov >= 0.85),
    ]
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'WARN'}] {label}")


if __name__ == "__main__":
    main()
