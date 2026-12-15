"""Validate an image dataset: shapes, frame/state alignment, block visibility, and GIF previews.

For each camera, the red block's center is projected into every stored frame. A frame counts as
"found" when red pixels lie near that point; red pixels far from it point to a misaligned frame or
a wrong crop. "Found" is lenient (a sliver of red is enough), so `--visibility N` also replays the
first N episodes from their seeds and measures the exact visible fraction of the block with
segmentation renders (arm shown vs. arm hidden).

Usage:
    python scripts/data/check_images.py --dir data/img_pilot --gifs 5
    python scripts/data/check_images.py --visibility 20
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np
from PIL import Image

from sim.camera import project_to_image
from sim.config import (
    ACTION_DT,
    CAM_HEIGHT,
    CAM_WIDTH,
    DATA_DIR,
    DATASET_CAMERAS,
    IMG_SIZE,
    N_ACTIONS,
    PUSH_PROB,
    RENDERS_DIR,
)
from sim.policy import run_episode
from sim.robot import load_model

BLOCK_CENTER_Z = 0.02  # 4 cm cube resting on the table
ARM_GEOM_GROUP = 2     # Panda visual meshes (MuJoCo Menagerie) live in geom group 2


def red_mask(images):
    """Boolean mask of red-block pixels for (..., H, W, 3) uint8 images."""
    img = images.astype(np.int16)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (r > 90) & (r > 2 * g) & (r > 2 * b)


def pushing_frames(block_pos):
    """Frames where the block moves in the transition into or out of them."""
    moved = np.linalg.norm(np.diff(block_pos, axis=0), axis=1) > 1e-3
    pushing = np.zeros(len(block_pos), bool)
    pushing[:-1] |= moved
    pushing[1:] |= moved
    return pushing


def write_gif(path, frames_by_cam, duration_ms):
    """Save one episode as a GIF with the cameras side by side."""
    names = list(frames_by_cam)
    pad = 4
    width = len(names) * IMG_SIZE + (len(names) - 1) * pad
    tiles = []
    for t in range(len(frames_by_cam[names[0]])):
        row = np.full((IMG_SIZE, width, 3), 255, np.uint8)
        for j, name in enumerate(names):
            x = j * (IMG_SIZE + pad)
            row[:, x:x + IMG_SIZE] = frames_by_cam[name][t]
        tiles.append(Image.fromarray(row))
    tiles[0].save(path, save_all=True, append_images=tiles[1:], duration=duration_ms, loop=0)


def replay_visibility(model, seeds, crops, n_actions, push_prob):
    """Replay episodes from their seeds; return per-camera visible block fractions and pushing masks."""
    renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
    renderer.enable_segmentation_rendering()
    opt_all = mujoco.MjvOption()
    opt_no_arm = mujoco.MjvOption()
    opt_no_arm.geomgroup[ARM_GEOM_GROUP] = 0
    block_geom = model.body_geomadr[model.body("red_block").id]
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)

    def block_pixels(data, camera, crop, option):
        renderer.update_scene(data, camera=camera, scene_option=option)
        seg = renderer.render()
        y0, y1, x0, x1 = crop
        seg = seg[y0:y1, x0:x1]
        return int(np.sum((seg[..., 0] == block_geom) & (seg[..., 1] == geom_type)))

    visible = {name: [] for name in crops}
    pushing = []

    def measure(data):
        for name, crop in crops.items():
            full = block_pixels(data, name, crop, opt_no_arm)
            shown = block_pixels(data, name, crop, opt_all)
            visible[name].append(shown / full if full else np.nan)
        return {}

    for seed in seeds:
        ep = run_episode(model, seed=int(seed), n_actions=n_actions, push_prob=push_prob, frame_fn=measure)
        pushing.extend(pushing_frames(ep["block_pos"]).tolist())
    renderer.close()
    return {name: np.asarray(v, dtype=float) for name, v in visible.items()}, np.asarray(pushing)


def main():
    parser = argparse.ArgumentParser(description="Validate an image pushing dataset.")
    parser.add_argument("--dir", type=Path, default=DATA_DIR / "img_dataset_5k", help="image dataset directory")
    parser.add_argument(
        "--pos-dir",
        type=Path,
        default=DATA_DIR / "pos_dataset",
        help="position dataset to compare trajectories with (skipped if missing)",
    )
    parser.add_argument("--gifs", type=int, default=3, help="number of episodes to export as GIFs")
    parser.add_argument("--gif-dir", type=Path, default=RENDERS_DIR / "image_dataset", help="GIF output directory")
    parser.add_argument("--radius", type=int, default=10, help="search window around the projected block (px)")
    parser.add_argument("--visibility", type=int, default=10, help="episodes to replay for exact visibility (0 = skip)")
    args = parser.parse_args()

    files = sorted(args.dir.glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"No ep_*.npz files found in {args.dir}")
    meta_path = args.dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    with np.load(files[0]) as ep:
        cameras = [k[len("images_"):] for k in ep.files if k.startswith("images_")]
    if not cameras:
        raise ValueError(f"{files[0].name} has no images_<camera> arrays")
    # Prefer the crop recorded in meta.json: older datasets may hold cameras that are no longer in DATASET_CAMERAS
    crops = {}
    for name in cameras:
        crop = meta.get("cameras", {}).get(name, {}).get("crop_y0_y1_x0_x1") or DATASET_CAMERAS.get(name)
        if crop is None:
            raise ValueError(f"No crop for camera '{name}' in {meta_path.name} or sim.config.DATASET_CAMERAS")
        crops[name] = tuple(crop)

    # Both cameras are fixed in the world, so their poses don't depend on the robot state.
    model = load_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    mujoco.mj_forward(model, data)

    gif_ids = set()
    if args.gifs > 0:
        gif_ids = set(np.linspace(0, len(files) - 1, min(args.gifs, len(files))).round().astype(int).tolist())
        args.gif_dir.mkdir(parents=True, exist_ok=True)

    r = args.radius
    counts = {name: {"found": 0, "elsewhere": 0, "push_found": 0} for name in cameras}
    n_frames = n_push = n_transitions = 0
    shape_errors, gif_paths, seeds = [], [], []
    same_as_pos, n_pos_compared = 0, 0

    for i, path in enumerate(files):
        with np.load(path) as ep:
            block_pos = ep["block_pos"]
            seeds.append(int(ep["seed"]))
            n = len(block_pos)
            n_frames += n
            n_transitions += len(ep["actions"])
            pushing = pushing_frames(block_pos)
            n_push += int(pushing.sum())
            centers = np.column_stack([block_pos, np.full(n, BLOCK_CENTER_Z)])

            frames_by_cam = {}
            for name in cameras:
                imgs = ep[f"images_{name}"]
                if imgs.shape != (n, IMG_SIZE, IMG_SIZE, 3) or imgs.dtype != np.uint8:
                    shape_errors.append(f"{path.name}/{name}: {imgs.shape} {imgs.dtype}")
                    continue
                uv = project_to_image(model, data, name, centers, crop=crops[name])
                mask = red_mask(imgs)
                for t in range(n):
                    u, v = int(round(uv[t, 0])), int(round(uv[t, 1]))
                    window = mask[t, max(0, v - r):max(0, v + r + 1), max(0, u - r):max(0, u + r + 1)]
                    if window.any():
                        counts[name]["found"] += 1
                        counts[name]["push_found"] += int(pushing[t])
                    elif mask[t].any():
                        counts[name]["elsewhere"] += 1
                frames_by_cam[name] = imgs

            pos_path = args.pos_dir / path.name
            if pos_path.exists():
                with np.load(pos_path) as pos:
                    n_pos_compared += 1
                    same_as_pos += all(
                        np.array_equal(pos[k], ep[k]) for k in ("ee_pos", "block_pos", "block_yaw", "actions")
                    )

        if i in gif_ids and frames_by_cam:
            gif_path = args.gif_dir / f"{path.stem}.gif"
            write_gif(gif_path, frames_by_cam, int(1000 * ACTION_DT))
            gif_paths.append(gif_path)

    size = sum(p.stat().st_size for p in files)
    print(
        f"Episodes: {len(files)} | transitions: {n_transitions} | frames per camera: {n_frames} "
        f"({100.0 * n_push / n_frames:.0f}% pushing) | size {size / 1e9:.2f} GB "
        f"({size / n_frames / len(cameras) / 1024:.1f} KB per frame per camera)"
    )
    if n_pos_compared:
        print(f"Same trajectories as {args.pos_dir}: {same_as_pos}/{n_pos_compared} episodes")
    else:
        print(f"Trajectory comparison skipped (no matching files in {args.pos_dir})")

    print(f"\nRed block found at its projected position (window +/-{r} px; a sliver of red counts):")
    for name in cameras:
        c = counts[name]
        print(
            f"  {name:9s} all frames {100.0 * c['found'] / n_frames:5.1f}% | "
            f"pushing frames {100.0 * c['push_found'] / max(1, n_push):5.1f}% | "
            f"red away from the block {100.0 * c['elsewhere'] / n_frames:4.1f}%"
        )

    if args.visibility > 0:
        vis_seeds = seeds[:args.visibility]
        visible, push_mask = replay_visibility(
            model,
            vis_seeds,
            crops,
            meta.get("n_actions_max", N_ACTIONS),
            meta.get("push_prob", PUSH_PROB),
        )
        print(f"\nExact visible fraction of the block (segmentation replay of {len(vis_seeds)} episodes):")
        for name in cameras:
            v = visible[name]
            ok = ~np.isnan(v)
            print(
                f"  {name:9s} median {100.0 * np.median(v[ok]):3.0f}% | "
                f"under half in {100.0 * np.mean(v[ok] < 0.5):3.0f}% of frames, "
                f"{100.0 * np.mean(v[ok & push_mask] < 0.5):3.0f}% of pushing frames"
            )

    if gif_paths:
        print("\nGIFs: " + ", ".join(str(p) for p in gif_paths))

    print("\n=== Checklist ===")
    checks = [("Shapes and dtypes", not shape_errors)]
    if n_pos_compared:
        checks.append(("Same trajectories as the position dataset", same_as_pos == n_pos_compared))
    for name in cameras:
        checks.append((f"{name}: red pixels away from the block < 2% (alignment)",
                       counts[name]["elsewhere"] / n_frames < 0.02))
    if "front" in cameras:
        checks.append(("front: block found in >= 90% of frames", counts["front"]["found"] / n_frames >= 0.90))
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    for err in shape_errors[:10]:
        print(f"    {err}")


if __name__ == "__main__":
    main()
