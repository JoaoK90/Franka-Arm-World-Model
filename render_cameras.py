"""Render the scene's cameras to PNG files (no window needed).

Usage (conda activate AI):  python sim\\render_cameras.py
"""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SCENE = HERE / "franka_table.xml"
OUT = HERE / "renders"


def save_png(path, rgb):
    # Tiny PNG writer so we don't need extra packages.
    import struct, zlib
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    for _ in range(500):  # let the blocks settle
        mujoco.mj_step(model, data)

    OUT.mkdir(exist_ok=True)
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        for cam in ("overhead", "front"):
            renderer.update_scene(data, camera=cam)
            img = renderer.render()
            save_png(OUT / f"{cam}.png", np.ascontiguousarray(img))
            print("saved", OUT / f"{cam}.png")


if __name__ == "__main__":
    main()
