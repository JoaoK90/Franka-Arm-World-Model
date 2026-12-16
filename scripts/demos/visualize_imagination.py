"""Watch what DINO-WM imagines while visual MPC pushes the block: one GIF per task.

Each frame of a GIF is one control step, as five panels:

    camera        the real front-camera frame, with the plan the controller chose drawn on it: the
                  gripper path it will follow (white) and where the model expects the block to go
                  (yellow, read out of the imagined frames by the probe)
    decoded now   the current frame's tokens decoded back to an image (the decoder's own error)
    imagined +1   the frame DINO-WM expects after the first action of the plan
    imagined +K   the frame it expects at the end of the plan (K = CEM horizon)
    goal          the goal image

The imagined panels decode tokens the world model predicted, never a rendered frame, so they show the
scene the planner believes in. The decoder (scripts/train/train_decoder.py) is only used here.

Usage:
    python scripts/demos/visualize_imagination.py --suite hard --trials 3          # the final model (defaults)
    python scripts/demos/visualize_imagination.py --ckpt checkpoints/dino_wm_small.pt --probe checkpoints/token_probe_2k.pt
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image, ImageDraw

from models.decoder import TokenDecoder
from models.device import get_device
from models.dino_encoder import DinoEncoder
from models.dino_wm import TokenPredictor
from models.probe import load_probe
from planning.cem import CEMPlanner
from planning.costs import gripper_kinematics
from planning.mpc import POSITION_SURPRISE_M, MPCAgent
from planning.visual_mpc import (
    BLOCK_CENTER_Z,
    TokenWorldModel,
    VisualObserver,
    make_visual_cost,
    probe_block_surprise,
    read_goal_from_pixels,
    render_goal_image,
)
from sim.camera import CameraRig, project_to_image
from sim.config import RENDERS_DIR, TIP_Z, VISION_CAMERA, VISION_CROP
from sim.env import TASK_SUITES, PushEnv, sample_tasks
from sim.robot import load_model
from sim.utils import save_gif

PANEL = 224
HEADER = 18


def draw_path(img, uv, color, radius=2):
    """Dots at the (N, 2) pixel positions `uv` on a PIL image."""
    draw = ImageDraw.Draw(img)
    for u, v in uv:
        draw.ellipse([u - radius, v - radius, u + radius, v + radius], fill=color)


def with_header(img, text):
    """(H, W, 3) uint8 -> PIL image with a white strip and `text` on top."""
    out = Image.new("RGB", (img.shape[1], img.shape[0] + HEADER), "white")
    out.paste(Image.fromarray(img), (0, HEADER))
    ImageDraw.Draw(out).text((4, 3), text, fill=(0, 0, 0))
    return out


def compose(panels):
    """Concatenate PIL panels horizontally with 4 px white gaps."""
    w = sum(p.width for p in panels) + 4 * (len(panels) - 1)
    out = Image.new("RGB", (w, panels[0].height), "white")
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + 4
    return np.asarray(out)


def main():
    parser = argparse.ArgumentParser(description="GIFs of what DINO-WM imagines during visual MPC.")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "dino_wm_final_a.pt")
    parser.add_argument("--probe", type=Path, default=ROOT / "checkpoints" / "token_probe_final.pt")
    parser.add_argument("--decoder", type=Path, default=ROOT / "checkpoints" / "token_decoder.pt")
    parser.add_argument("--suite", choices=TASK_SUITES, default="hard")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--tol", type=float, default=0.020)
    parser.add_argument("--goal-from", choices=("image", "pixels", "true"), default="pixels")
    parser.add_argument("--gripper-from", choices=("probe", "kinematics"), default="kinematics")
    parser.add_argument("--ee-shaping", type=float, default=0.15)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--elites", type=int, default=32)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=RENDERS_DIR / "imagination")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (default: auto)")
    args = parser.parse_args()

    device = get_device(args.device)
    predictor, meta = TokenPredictor.load_checkpoint(args.ckpt, device=device)
    decoder, dec_meta = TokenDecoder.load_checkpoint(args.decoder, device=device)
    probe = load_probe(args.probe, device=device)[0]
    encoder = DinoEncoder(meta.get("encoder", "dinov2_vits14"), pool_grid=meta.get("grid", 8), device=device)
    model = load_model()
    env = PushEnv(model)
    rig = CameraRig(model, cameras={VISION_CAMERA: VISION_CROP})
    wm = TokenWorldModel(predictor)
    observer = VisualObserver(rig, encoder, wm)
    planner = CEMPlanner(horizon=args.horizon, num_samples=args.samples, num_elites=args.elites,
                         num_iters=args.iters, device=device)
    agent = MPCAgent(planner, wm, surprise_fn=probe_block_surprise(probe, wm), surprise_threshold=POSITION_SURPRISE_M)
    gripper_source = (lambda: wm.gripper_xy) if args.gripper_from == "kinematics" else None
    print(f"=== Imagination GIFs: {args.ckpt.name} (proprio {predictor.use_proprio}), decoder "
          f"{dec_meta.get('val_psnr_db', float('nan')):.1f} dB, {args.suite} x {args.trials} ===", flush=True)

    for i, task in enumerate(sample_tasks(args.trials, seed=100, suite=args.suite)):
        t0 = time.time()
        torch.manual_seed(i)
        env.reset(task)
        goal_img = render_goal_image(model, env.data, rig, task, env.q, "behind")
        goal_xy = task.goal_xy if args.goal_from == "true" else None
        if args.goal_from == "pixels":
            goal_xy, _ = read_goal_from_pixels(model, env.data, rig, task, env.q)
        cost_fn, _ = make_visual_cost("contact", observer.encode(goal_img), probe, predictor, goal_xy=goal_xy,
                                      ee_shaping=args.ee_shaping, gripper_source=gripper_source)
        observer.reset()
        agent.reset(cost_fn, seed=i)
        frames, success = [], False
        for step in range(args.max_steps + 1):
            state = observer(env)
            dist = float(np.linalg.norm(env.block_xy() - task.goal_xy))
            if dist <= args.tol or step == args.max_steps:
                success = dist <= args.tol
                with torch.no_grad():
                    now = decoder.decode(predictor.denormalize(wm.newest_frame(state)[None]), size=PANEL)[0]
                blank = np.full((PANEL, PANEL, 3), 245, dtype=np.uint8)
                done = "success" if success else "out of steps"
                frames.append(compose([with_header(observer.last_image, f"camera, end ({100 * dist:.1f} cm)"),
                                       with_header(now, "decoded now"), with_header(blank, done),
                                       with_header(blank, done), with_header(goal_img, "goal")]))
                break
            action = agent.act(state)
            with torch.no_grad():
                plan = agent.last_plan[None]
                raw = predictor.denormalize(wm.rollout(state[None], plan)[0])  # (K+1, N, D): now, then imagined
                decoded = decoder.decode(raw, size=PANEL)
                block_path = probe.predict(raw)[:, 2:4].cpu().numpy()
                ee_path = gripper_kinematics(wm.gripper_xy, plan)[0].cpu().numpy()
            cam = Image.fromarray(observer.last_image)
            z_block = np.full((len(block_path), 1), BLOCK_CENTER_Z)
            z_tip = np.full((len(ee_path), 1), TIP_Z)
            draw_path(cam, project_to_image(model, env.data, VISION_CAMERA, np.hstack([ee_path, z_tip]), crop=VISION_CROP),
                      (255, 255, 255))
            draw_path(cam, project_to_image(model, env.data, VISION_CAMERA, np.hstack([block_path, z_block]),
                                            crop=VISION_CROP), (255, 215, 0), radius=3)
            k = len(decoded) - 1
            frames.append(compose([
                with_header(np.asarray(cam), f"camera, step {step} ({100 * dist:.1f} cm)"),
                with_header(decoded[0], "decoded now"),
                with_header(decoded[1], "imagined +1"),
                with_header(decoded[k], f"imagined +{k}"),
                with_header(goal_img, "goal"),
            ]))
            env.step(action)
        name = f"{args.suite}_task{i:02d}_{'win' if success else 'fail'}.gif"
        save_gif(args.out_dir / name, frames, fps=args.fps)
        print(f"task {i:2d} | {'OK  ' if success else 'FAIL'} | {len(frames) - 1:2d} steps | "
              f"{time.time() - t0:5.1f} s -> {args.out_dir / name}", flush=True)
    rig.close()


if __name__ == "__main__":
    main()
