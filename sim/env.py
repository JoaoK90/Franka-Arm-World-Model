"""The block-pushing benchmark as a small environment: sample tasks, start a trial, apply actions.

Shared by every controller (random, MLP MPC, visual MPC), so all of them run the same tasks
with the same start procedure and the same low-level control.
"""
from typing import NamedTuple

import mujoco
import numpy as np

from sim.config import ACTION_DT, BLOCK_INIT_X, BLOCK_INIT_Y, MOVE_FRAC, TIP_Z, X_RANGE, Y_RANGE
from sim.robot import block_yaw, get_state_6d, move_joints_smooth, set_block_pose, solve_ik

TASK_SUITES = ("standard", "hard")
START_XY = (0.45, 0.0)   # gripper start position (moved behind the block if they would overlap)
LOWER_DURATION = 0.6     # seconds for each of the two gripper-lowering moves


class PushTask(NamedTuple):
    """One benchmark task. Still unpacks like the old tuple: (bx, by, byaw), goal_xy, perturb_xy = task."""

    block_pose: tuple        # (x, y, yaw) of the block at the start
    goal_xy: np.ndarray      # float32 (2,)
    perturb_xy: np.ndarray   # float32 (2,): where a mid-run perturbation teleports the block


def sample_tasks(n_trials, seed=100, suite="standard"):
    """Sample benchmark tasks, plus a fixed perturbation target per task.

    Suites:
        standard  6-24 cm shifts in any direction
        hard      18-30 cm shifts back toward the robot: the gripper starts on the near side of
                  the block, so it has to travel around it first, and the push is longer than
                  one planning horizon
    """
    if suite not in TASK_SUITES:
        raise ValueError(f"Unknown task suite '{suite}' (choose from {TASK_SUITES})")
    rng = np.random.default_rng(seed=seed)
    tasks = []
    for _ in range(n_trials):
        if suite == "hard":
            while True:
                bx, gx = rng.uniform(*BLOCK_INIT_X, size=2)
                by, gy = rng.uniform(*BLOCK_INIT_Y, size=2)
                d = np.hypot(gx - bx, gy - by)
                if 0.18 <= d <= 0.30 and gx - bx <= -0.06:
                    break
            byaw = rng.uniform(0.0, 2.0 * np.pi)
        else:
            bx = rng.uniform(*BLOCK_INIT_X)
            by = rng.uniform(*BLOCK_INIT_Y)
            byaw = rng.uniform(0.0, 2.0 * np.pi)
            for _ in range(100):
                gx = rng.uniform(*BLOCK_INIT_X)
                gy = rng.uniform(*BLOCK_INIT_Y)
                d = np.hypot(gx - bx, gy - by)
                if 0.06 <= d <= 0.24:
                    break
        # Pre-sample a deterministic perturbation target so every controller gets the same one
        px = rng.uniform(*BLOCK_INIT_X)
        py = rng.uniform(*BLOCK_INIT_Y)
        tasks.append(PushTask((bx, by, byaw), np.array([gx, gy], dtype=np.float32), np.array([px, py], dtype=np.float32)))
    return tasks


class PushEnv:
    """A MuJoCo pushing scene driven by 2D gripper-tip deltas.

    `viewer` (optional) is a passive MuJoCo viewer kept in sync while the arm moves.
    """

    def __init__(self, model, viewer=None):
        self.model = model
        self.data = mujoco.MjData(model)
        self.viewer = viewer
        self.target = None  # commanded gripper tip (x, y, z)
        self.q = None       # current joint-space IK solution
        self.last_action = None  # executed (workspace-clipped) action of the last step, as recorded in the datasets
        self._step_counter = [0]

    def reset(self, task, start_xy=START_XY):
        """Place the block and lower the gripper to its start point. Returns False if the viewer closed."""
        model, data = self.model, self.data
        bx, by, byaw = task.block_pose
        self.last_action = None
        mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
        data.ctrl[7] = 0  # close the gripper
        set_block_pose(model, data, bx, by, byaw)
        mujoco.mj_forward(model, data)

        # Start at a fixed safe point, moved behind the block if they would overlap
        self.target = np.array([start_xy[0], start_xy[1], TIP_Z], dtype=float)
        if np.linalg.norm(self.target[:2] - np.array([bx, by])) < 0.07:
            self.target[:2] = np.clip([bx - 0.08, by], [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])

        # Lower in two stages (above, then down) so the gripper never sweeps the block
        self.q = solve_ik(model, data, np.array([self.target[0], self.target[1], 0.15]), data.qpos[:7].copy())
        if not self._move(LOWER_DURATION, 0.7):
            return False
        self.q = solve_ik(model, data, self.target, self.q)
        return self._move(LOWER_DURATION, 0.7)

    def step(self, action):
        """Move the gripper tip by a 2D action (clipped to the workspace). Returns False if the viewer closed."""
        prev = self.target[:2].copy()
        self.target[:2] = np.clip(prev + action, [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])
        self.last_action = self.target[:2] - prev
        self.q = solve_ik(self.model, self.data, self.target, self.q)
        return self._move(ACTION_DT, MOVE_FRAC)

    def move_block(self, xy):
        """Teleport the block to `xy`, keeping its yaw (a scripted 'human' perturbation)."""
        set_block_pose(self.model, self.data, float(xy[0]), float(xy[1]), block_yaw(self.model, self.data))
        mujoco.mj_forward(self.model, self.data)

    def block_xy(self):
        """True block position (x, y), float64."""
        return self.data.body("red_block").xpos[:2].copy()

    def state_6d(self):
        """True 6D state [ee_x, ee_y, block_x, block_y, cos(yaw), sin(yaw)], float32."""
        return get_state_6d(self.model, self.data)

    def _move(self, duration, move_frac):
        return move_joints_smooth(self.model, self.data, self.q, duration, move_frac, self.viewer, self._step_counter)
