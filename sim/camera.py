"""Dataset camera rendering, plus the crop + resize shared by data collection and visual MPC.

Image-dataset frames are stored already cropped and resized, so encode them with
`DinoEncoder.encode_images(images, crop=None)`. Live frames during planning should go through
`CameraRig.capture` (or `crop_resize`) so they get exactly the same preprocessing.
"""
import mujoco
import numpy as np

from sim.config import CAM_HEIGHT, CAM_WIDTH, DATASET_CAMERAS, IMG_SIZE


def crop_resize(rgb, crop, size=IMG_SIZE):
    """Crop (y0, y1, x0, x1) from an (H, W, 3) uint8 image and resize it bilinearly to (size, size, 3) uint8.

    Uses half-pixel centers like torch's F.interpolate(mode="bilinear", align_corners=False),
    so the result matches the encoder's own crop-and-resize up to uint8 rounding.
    """
    y0, y1, x0, x1 = crop
    img = np.asarray(rgb)[y0:y1, x0:x1]
    h, w = img.shape[:2]
    if (h, w) == (size, size):
        return np.ascontiguousarray(img, dtype=np.uint8)

    img = img.astype(np.float32)
    ys = np.clip((np.arange(size) + 0.5) * h / size - 0.5, 0, h - 1)
    xs = np.clip((np.arange(size) + 0.5) * w / size - 0.5, 0, w - 1)
    y_lo, x_lo = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y_hi, x_hi = np.minimum(y_lo + 1, h - 1), np.minimum(x_lo + 1, w - 1)
    wy, wx = (ys - y_lo)[:, None, None], (xs - x_lo)[None, :, None]
    top = img[y_lo][:, x_lo] * (1 - wx) + img[y_lo][:, x_hi] * wx
    bottom = img[y_hi][:, x_lo] * (1 - wx) + img[y_hi][:, x_hi] * wx
    return np.clip(np.rint(top * (1 - wy) + bottom * wy), 0, 255).astype(np.uint8)


def project_to_image(model, data, camera, points, crop=None, size=IMG_SIZE):
    """Project world points (N, 3) to pixel coordinates (u, v).

    Returns coordinates in the 640x480 render, or in the resized crop when `crop` is given.
    Needs `data` after mj_forward so the camera pose is up to date.
    """
    cam_id = model.camera(camera).id
    rot = data.cam_xmat[cam_id].reshape(3, 3)
    focal = 0.5 * CAM_HEIGHT / np.tan(np.deg2rad(model.cam_fovy[cam_id]) / 2.0)
    pc = (np.asarray(points, dtype=float) - data.cam_xpos[cam_id]) @ rot  # camera frame, looking along -z
    uv = np.stack(
        [CAM_WIDTH / 2 + focal * pc[:, 0] / -pc[:, 2], CAM_HEIGHT / 2 - focal * pc[:, 1] / -pc[:, 2]],
        axis=-1,
    )
    if crop is not None:
        y0, y1, x0, x1 = crop
        uv = (uv - np.array([x0, y0])) * np.array([size / (x1 - x0), size / (y1 - y0)])
    return uv


def image_to_table(model, data, camera, uv, z=0.0, crop=None, size=IMG_SIZE):
    """Back-project pixels (N, 2) onto the horizontal plane at height z: inverse of `project_to_image`.

    Pixel coordinates are in the 640x480 render, or in the resized crop when `crop` is given. Needs
    `data` after mj_forward so the camera pose is up to date. Returns world (x, y) points (N, 2).
    """
    uv = np.atleast_2d(np.asarray(uv, dtype=float))
    if crop is not None:
        y0, y1, x0, x1 = crop
        uv = uv / np.array([size / (x1 - x0), size / (y1 - y0)]) + np.array([x0, y0])
    cam_id = model.camera(camera).id
    rot = data.cam_xmat[cam_id].reshape(3, 3)
    focal = 0.5 * CAM_HEIGHT / np.tan(np.deg2rad(model.cam_fovy[cam_id]) / 2.0)
    rays_cam = np.stack([(uv[:, 0] - CAM_WIDTH / 2) / focal, -(uv[:, 1] - CAM_HEIGHT / 2) / focal,
                         -np.ones(len(uv))], axis=-1)
    rays = rays_cam @ rot.T  # camera frame -> world frame
    origin = data.cam_xpos[cam_id]
    t = (z - origin[2]) / rays[:, 2]
    return (origin + t[:, None] * rays)[:, :2]


def red_block_mask(img):
    """(H, W) boolean mask of the red block's pixels in an RGB image (shadows and the gray arm stay out)."""
    rgb = img.astype(np.int32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 60) & (r > 2 * g) & (r > 2 * b)


def red_block_pixels(img, min_pixels=12):
    """Centroid (u, v) of the red block's pixels in an RGB image, or None if fewer than min_pixels are visible."""
    mask = red_block_mask(img)
    if mask.sum() < min_pixels:
        return None
    vs, us = np.nonzero(mask)
    return np.array([us.mean(), vs.mean()])


class CameraRig:
    """Offscreen renderer returning each dataset camera as a cropped, resized uint8 RGB image."""

    def __init__(self, model, cameras=None, img_size=IMG_SIZE):
        self.cameras = dict(DATASET_CAMERAS if cameras is None else cameras)
        self.img_size = img_size
        self.renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)

    def capture(self, data):
        """Render every camera for the current state -> {name: (img_size, img_size, 3) uint8}."""
        images = {}
        for name, crop in self.cameras.items():
            self.renderer.update_scene(data, camera=name)
            images[name] = crop_resize(self.renderer.render(), crop, self.img_size)
        return images

    def close(self):
        self.renderer.close()
