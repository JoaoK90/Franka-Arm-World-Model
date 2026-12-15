"""Small image file helpers shared across scripts (PNG via stdlib; GIF via Pillow, a matplotlib dependency)."""
import struct
import zlib
from pathlib import Path

import numpy as np


def save_png(path, rgb):
    """Write an (H, W, 3) uint8 RGB array to a PNG file using stdlib only."""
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


def save_gif(path, frames, fps=8):
    """Write a sequence of (H, W, 3) uint8 frames to an animated, looping GIF."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(np.asarray(f, dtype=np.uint8)) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0)


def side_by_side(left, right, gap=6):
    """Place two equally tall (H, W, 3) uint8 images next to each other with a white gap."""
    spacer = np.full((left.shape[0], gap, 3), 255, dtype=np.uint8)
    return np.concatenate([left, spacer, right], axis=1)
