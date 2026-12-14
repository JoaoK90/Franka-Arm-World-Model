"""Shared paths and physical conventions for simulation, data collection, and planning."""
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
SCENE_XML = ASSETS_DIR / "franka_table.xml"
DATA_DIR = ROOT_DIR / "data"
RENDERS_DIR = ROOT_DIR / "renders"

# Robot kinematics
TIP_OFFSET = np.array([0.0, 0.0, 0.1034], dtype=float)  # from "hand" body to between fingertips
GRIPPER_DOWN = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
ARM_BODIES = frozenset({
    "link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7",
    "hand", "left_finger", "right_finger",
})

# Pushing task conventions
N_ACTIONS = 50             # max actions per episode
ACTION_DT = 0.3            # seconds per action (0.15 s smooth ramp + 0.15 s hold)
MOVE_FRAC = 0.5            # fraction of ACTION_DT spent ramping to target
MAX_STEP = 0.025           # max 2D action per step in meters (2.5 cm)
TIP_Z = 0.025              # gripper tip height above table (fingertips ~1.6 cm)
X_RANGE = (0.35, 0.75)     # safe workspace X bounds (meters)
Y_RANGE = (-0.22, 0.22)    # safe workspace Y bounds (meters)
BLOCK_INIT_X = (0.42, 0.68)
BLOCK_INIT_Y = (-0.15, 0.15)
PUSH_PROB = 0.85           # probability of a scripted noisy push vs. smooth random walk

# Overhead camera & vision preprocessing
CAM_WIDTH = 640
CAM_HEIGHT = 480
OVERHEAD_CROP = (130, 410, 180, 460)  # (y0, y1, x0, x1) 280x280 square around workspace
IMG_SIZE = 224
PARK_XY = (0.36, -0.20)               # fixed arm parking spot at workspace edge for goal images
