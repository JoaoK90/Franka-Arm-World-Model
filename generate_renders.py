"""Generate overhead renders with red_block placed across a grid of (x, y) coordinates.

Usage (conda activate AI): python sim\\render_grid.py
"""
from pathlib import Path
import struct
import zlib

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SCENE = HERE / "franka_table.xml"
OUT = HERE / "renders_overhead"

# Grid configuration
X_MIN, X_MAX, NUM_X = 0.30, 0.80, 6   # e.g., 0.30, 0.40, 0.50, 0.60, 0.70, 0.80
Y_MIN, Y_MAX, NUM_Y = -0.35, 0.35, 8  # e.g., 8 steps across [-0.35, 0.35]


def save_png(path, rgb):
    # Tiny PNG writer so we don't need extra packages.
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = b"\x89PNG\r\n\x1a\n" + chunk(
        b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    )
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    ready_key_id = model.key("ready").id

    # Locate red_block's freejoint index in data.qpos
    red_body_id = model.body("red_block").id
    red_jnt_id = model.body_jntadr[red_body_id]
    qpos_adr = model.jnt_qposadr[red_jnt_id]

    xs = np.linspace(X_MIN, X_MAX, NUM_X)
    ys = np.linspace(Y_MIN, Y_MAX, NUM_Y)

    OUT.mkdir(exist_ok=True)
    count = 0

    with mujoco.Renderer(model, height=480, width=640) as renderer:
        for x in xs:
            for y in ys:
                # 1. Reset robot and objects to the "ready" keyframe
                mujoco.mj_resetDataKeyframe(model, data, ready_key_id)

                # 2. Override red_block's [x, y, z] and reset quaternion to identity [1, 0, 0, 0]
                data.qpos[qpos_adr : qpos_adr + 3] = [x, y, 0.02]
                data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]

                # 3. Step physics briefly so contacts settle cleanly
                for _ in range(100):
                    mujoco.mj_step(model, data)

                # 4. Render strictly from the overhead camera
                renderer.update_scene(data, camera="overhead")
                img = renderer.render()

                filename = f"overhead_x{x:.3f}_y{y:+.3f}.png"
                save_png(OUT / filename, np.ascontiguousarray(img))
                count += 1

    print(f"Done! Saved {count} overhead renders to {OUT}")


if __name__ == "__main__":
    main()