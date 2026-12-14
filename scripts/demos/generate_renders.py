"""Generate overhead renders with red_block placed across a 6x8 grid into renders/overhead/.

Usage:
    python scripts/demos/generate_renders.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from sim.config import CAM_HEIGHT, CAM_WIDTH, RENDERS_DIR
from sim.robot import load_model, set_block_pose
from sim.utils import save_png

OUT_DIR = RENDERS_DIR / "overhead"
X_MIN, X_MAX, NUM_X = 0.30, 0.80, 6
Y_MIN, Y_MAX, NUM_Y = -0.35, 0.35, 8


def main():
    model = load_model()
    data = mujoco.MjData(model)
    ready_key_id = model.key("ready").id

    xs = np.linspace(X_MIN, X_MAX, NUM_X)
    ys = np.linspace(Y_MIN, Y_MAX, NUM_Y)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    count = 0

    with mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH) as renderer:
        for x in xs:
            for y in ys:
                mujoco.mj_resetDataKeyframe(model, data, ready_key_id)
                set_block_pose(model, data, x, y, yaw=0.0)
                for _ in range(100):
                    mujoco.mj_step(model, data)

                renderer.update_scene(data, camera="overhead")
                img = renderer.render()
                save_png(OUT_DIR / f"overhead_x{x:.3f}_y{y:+.3f}.png", np.ascontiguousarray(img))
                count += 1

    print(f"Done! Saved {count} overhead renders to {OUT_DIR}")


if __name__ == "__main__":
    main()
