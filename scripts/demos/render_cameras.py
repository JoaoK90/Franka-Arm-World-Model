"""Render the scene's cameras ("overhead" and "front") to renders/cameras/ offscreen.

Usage:
    python scripts/demos/render_cameras.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from sim.config import CAM_HEIGHT, CAM_WIDTH, RENDERS_DIR
from sim.robot import load_model
from sim.utils import save_png


def main():
    model = load_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    for _ in range(500):  # let the block settle
        mujoco.mj_step(model, data)

    out_dir = RENDERS_DIR / "cameras"
    out_dir.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH) as renderer:
        for cam in ("overhead", "front"):
            renderer.update_scene(data, camera=cam)
            img = renderer.render()
            out_path = out_dir / f"{cam}.png"
            save_png(out_path, np.ascontiguousarray(img))
            print("saved", out_path)


if __name__ == "__main__":
    main()
