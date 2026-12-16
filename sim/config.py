"""Shared paths and physical conventions for simulation, data collection, and planning."""
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
SCENE_XML = ASSETS_DIR / "franka_table.xml"
DATA_DIR = ROOT_DIR / "data"
RENDERS_DIR = ROOT_DIR / "renders"


def repo_path(path):
    """`path` as saved in checkpoint metadata and result files: relative to the repository root, with
    forward slashes, so no machine-specific prefix is stored. A path outside the repository keeps only
    its last component."""
    if path is None:
        return None
    p = Path(str(path).replace("\\", "/"))
    try:
        return p.resolve().relative_to(ROOT_DIR).as_posix()
    except (ValueError, OSError):
        return p.name if p.is_absolute() else p.as_posix()

# Robot kinematics
TIP_OFFSET = np.array([0.0, 0.0, 0.1034], dtype=float)
GRIPPER_DOWN = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
ARM_BODIES = frozenset({
    "link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7",
    "hand", "left_finger", "right_finger",
})

# Pushing task conventions
N_ACTIONS = 50             # max actions per episode
ACTION_DT = 0.3            # seconds per action (ramp + hold)
MOVE_FRAC = 0.5            # fraction of ACTION_DT spent ramping to target
MAX_STEP = 0.025           # max 2D action per step in meters
TIP_Z = 0.025              # gripper tip height above table (meters)
X_RANGE = (0.35, 0.75)     # workspace X bounds (meters)
Y_RANGE = (-0.22, 0.22)    # workspace Y bounds (meters)
BLOCK_INIT_X = (0.42, 0.68)
BLOCK_INIT_Y = (-0.15, 0.15)
PUSH_PROB = 0.85           # probability of a scripted push vs. random walk

# Cameras & vision preprocessing
CAM_WIDTH = 640
CAM_HEIGHT = 480
OVERHEAD_CROP = (130, 410, 180, 460)  # (y0, y1, x0, x1) square workspace crop
FRONT_CROP = (189, 419, 258, 488)     # (y0, y1, x0, x1) square workspace crop of the side camera
IMG_SIZE = 224
PARK_XY = (0.36, -0.20)               # fixed arm parking position for goal images
ARM_GEOM_GROUP = 2                    # Panda visual meshes (MuJoCo Menagerie) live in geom group 2

# Vision camera: the one view used by the image dataset, the encoder and visual MPC.
# "front" (side view) sees the block in almost every pushing frame but compresses depth (y) about 2x;
# "overhead" matches the lab mount, but the arm hides the block in most pushing frames,
# so it is kept only for visualization renders.
VISION_CAMERA = "front"
VISION_CROP = FRONT_CROP

# Image dataset views: camera name -> crop of the 640x480 render (resized to IMG_SIZE).
DATASET_CAMERAS = {VISION_CAMERA: VISION_CROP}
