"""Exploration policy and single-episode runner for 2D block pushing."""
import time

import mujoco
import mujoco.viewer
import numpy as np

from sim.config import (
    ACTION_DT,
    BLOCK_INIT_X,
    BLOCK_INIT_Y,
    MAX_STEP,
    MOVE_FRAC,
    N_ACTIONS,
    PUSH_PROB,
    TIP_Z,
    X_RANGE,
    Y_RANGE,
)
from sim.robot import block_yaw, move_joints_smooth, set_block_pose, solve_ik, tip_position


def clip_action(delta, max_step=MAX_STEP):
    """Clip a 2D action vector elementwise to [-max_step, +max_step]."""
    return np.clip(delta, -max_step, max_step)


class MixedPolicy:
    """~85% scripted noisy pushes through the block, ~15% smooth random walk."""

    def __init__(self, rng, push_prob=PUSH_PROB):
        self.rng = rng
        self.push_prob = push_prob
        self.mode = None
        self.steps_left = 0
        self.push_dir = np.array([1.0, 0.0])
        self.contact_offset = 0.0
        self.rw_dir = np.zeros(2)
        self._first_segment = True

    def _start_segment(self, ee_xy, block_xy):
        if self._first_segment:
            self._first_segment = False
            # Start pushing straight from the initial staging point next to the block
            vec = block_xy - ee_xy
            dist = np.linalg.norm(vec)
            if dist > 1e-4 and self.rng.random() < self.push_prob:
                self.push_dir = vec / dist
                self.contact_offset = self.rng.uniform(-0.010, 0.010)
                self.mode = "push"
                self.steps_left = int(self.rng.integers(10, 16))
                return

        if self.rng.random() < self.push_prob:
            for _ in range(10):
                goal = np.array([
                    self.rng.uniform(*BLOCK_INIT_X),
                    self.rng.uniform(*BLOCK_INIT_Y),
                ])
                vec = goal - block_xy
                dist = np.linalg.norm(vec)
                if dist > 0.06:
                    self.push_dir = vec / dist
                    break
            else:
                angle = self.rng.uniform(0.0, 2.0 * np.pi)
                self.push_dir = np.array([np.cos(angle), np.sin(angle)])

            self.contact_offset = self.rng.uniform(-0.012, 0.012)
            self.mode = "approach"
            self.steps_left = 12
        else:
            angle = self.rng.uniform(0.0, 2.0 * np.pi)
            self.rw_dir = np.array([np.cos(angle), np.sin(angle)])
            self.mode = "random_walk"
            self.steps_left = int(self.rng.integers(4, 9))

    def act(self, ee_xy, block_xy):
        if self.mode is None or self.steps_left <= 0:
            self._start_segment(ee_xy, block_xy)

        self.steps_left -= 1

        if self.mode == "random_walk":
            angle = np.arctan2(self.rw_dir[1], self.rw_dir[0]) + self.rng.normal(0.0, 0.5)
            self.rw_dir = np.array([np.cos(angle), np.sin(angle)])
            speed = self.rng.uniform(0.010, MAX_STEP)
            return clip_action(speed * self.rw_dir)

        u = self.push_dir
        u_perp = np.array([-u[1], u[0]])

        if self.mode == "approach":
            behind = block_xy - 0.048 * u + self.contact_offset * u_perp
            behind[0] = np.clip(behind[0], *X_RANGE)
            behind[1] = np.clip(behind[1], *Y_RANGE)

            to_behind = behind - ee_xy
            dist_behind = np.linalg.norm(to_behind)
            if dist_behind < 0.022:
                self.mode = "push"
                self.steps_left = int(self.rng.integers(10, 17))
            else:
                # Steer around the block if it sits directly between gripper and staging point
                to_block = block_xy - ee_xy
                proj = np.dot(to_block, to_behind) / (dist_behind + 1e-8)
                perp_dist = np.linalg.norm(to_block - proj * (to_behind / (dist_behind + 1e-8)))
                if 0.0 < proj < dist_behind and perp_dist < 0.055:
                    side = 1.0 if np.dot(ee_xy - block_xy, u_perp) >= 0 else -1.0
                    waypoint = block_xy + side * 0.070 * u_perp
                    waypoint[0] = np.clip(waypoint[0], *X_RANGE)
                    waypoint[1] = np.clip(waypoint[1], *Y_RANGE)
                    step = waypoint - ee_xy
                else:
                    step = to_behind

                norm = np.linalg.norm(step)
                if norm > MAX_STEP:
                    step = step / norm * MAX_STEP
                return clip_action(step + self.rng.normal(0.0, 0.002, size=2))

        # mode == "push": track through the current block center along push_dir with small noise
        aim = block_xy + 0.035 * u + 0.5 * self.contact_offset * u_perp
        to_aim = aim - ee_xy
        dist_aim = np.linalg.norm(to_aim)
        push_vec = (to_aim / dist_aim) if dist_aim > 1e-6 else u
        step = self.rng.uniform(0.020, MAX_STEP) * push_vec
        return clip_action(step + self.rng.normal(0.0, 0.002, size=2))


def run_episode(
    model,
    seed=0,
    n_actions=N_ACTIONS,
    push_prob=PUSH_PROB,
    show_viewer=False,
    verbose=False,
    frame_fn=None,
):
    """Run one pushing episode and return recorded states and clipped actions.

    Returns a dict with float32 arrays (or None if the viewer was closed early):
        ee_pos:    (T + 1, 3) measured gripper tip position (x, y, z)
        ee_target: (T + 1, 2) commanded gripper tip target (x, y)
        block_pos: (T + 1, 2) red_block center (x, y)
        block_yaw: (T + 1,)   red_block yaw (rad)
        qpos_arm:  (T + 1, 7) arm joint angles (rad)
        actions:   (T, 2)     clipped executed actions: ee_target[t + 1] - ee_target[t]
        seed:      int64 scalar

    If `frame_fn(data) -> {camera: image}` is given (e.g. `sim.camera.CameraRig.capture`), it is
    called at s_0 and after every action, adding `images_<camera>`: (T + 1, H, W, 3) uint8 arrays
    where frame t shows state t. Rendering does not change the simulation.
    """
    rng = np.random.default_rng(seed=seed)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    data.ctrl[7] = 0  # close gripper

    bx = rng.uniform(*BLOCK_INIT_X)
    by = rng.uniform(*BLOCK_INIT_Y)
    byaw = rng.uniform(0.0, 2.0 * np.pi)
    set_block_pose(model, data, bx, by, byaw)
    mujoco.mj_forward(model, data)

    viewer = mujoco.viewer.launch_passive(model, data) if show_viewer else None
    step_counter = [0]

    try:
        # 1) Lower gripper near the block in two stages so we don't sweep it while descending
        angle = rng.uniform(0.0, 2.0 * np.pi)
        target = np.array([bx + 0.07 * np.cos(angle), by + 0.07 * np.sin(angle), TIP_Z])
        target[0] = np.clip(target[0], *X_RANGE)
        target[1] = np.clip(target[1], *Y_RANGE)

        q = solve_ik(model, data, np.array([target[0], target[1], 0.15]), data.qpos[:7].copy())
        if not move_joints_smooth(model, data, q, 0.8, 0.7, viewer, step_counter):
            return None
        q = solve_ik(model, data, target, q)
        if not move_joints_smooth(model, data, q, 0.8, 0.7, viewer, step_counter):
            return None

        # Record initial state s_0
        ee_pos_list = [tip_position(model, data).copy()]
        ee_target_list = [target[:2].copy()]
        block_pos_list = [data.body("red_block").xpos[:2].copy()]
        block_yaw_list = [block_yaw(model, data)]
        qpos_arm_list = [data.qpos[:7].copy()]
        actions_list = []
        frames = [frame_fn(data)] if frame_fn is not None else None

        policy = MixedPolicy(rng, push_prob=push_prob)

        # 2) Execute up to n_actions steps
        for k in range(n_actions):
            prev_target = target[:2].copy()
            raw_action = policy.act(ee_pos_list[-1][:2], block_pos_list[-1])
            target[:2] = prev_target + raw_action
            target[0] = np.clip(target[0], *X_RANGE)
            target[1] = np.clip(target[1], *Y_RANGE)
            action = target[:2] - prev_target

            q = solve_ik(model, data, target, q)
            if not move_joints_smooth(model, data, q, ACTION_DT, MOVE_FRAC, viewer, step_counter):
                return None

            cur_ee = tip_position(model, data).copy()
            cur_block = data.body("red_block").xpos[:2].copy()
            actions_list.append(action.copy())
            ee_pos_list.append(cur_ee)
            ee_target_list.append(target[:2].copy())
            block_pos_list.append(cur_block)
            block_yaw_list.append(block_yaw(model, data))
            qpos_arm_list.append(data.qpos[:7].copy())
            if frames is not None:
                frames.append(frame_fn(data))

            if verbose and k % 10 == 0:
                err = np.linalg.norm(cur_ee - target)
                print(
                    f"action {k:2d} [{policy.mode:11s}]: dx={action[0]:+.3f} dy={action[1]:+.3f}  "
                    f"target=({target[0]:.3f}, {target[1]:.3f})  tip error={1000 * err:.1f} mm"
                )

            if not (X_RANGE[0] - 0.02 <= cur_block[0] <= X_RANGE[1] + 0.02 and
                    Y_RANGE[0] - 0.02 <= cur_block[1] <= Y_RANGE[1] + 0.02):
                if verbose:
                    print(f"Block left workspace at step {k}; stopping episode early.")
                break

        if viewer is not None:
            print("Done. Close the window to exit.")
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(model.opt.timestep)
    finally:
        if viewer is not None and viewer.is_running():
            viewer.close()

    episode = {
        "ee_pos": np.asarray(ee_pos_list, dtype=np.float32),
        "ee_target": np.asarray(ee_target_list, dtype=np.float32),
        "block_pos": np.asarray(block_pos_list, dtype=np.float32),
        "block_yaw": np.asarray(block_yaw_list, dtype=np.float32),
        "qpos_arm": np.asarray(qpos_arm_list, dtype=np.float32),
        "actions": np.asarray(actions_list, dtype=np.float32),
        "seed": np.int64(seed),
    }
    if frames is not None:
        for name in frames[0]:
            episode[f"images_{name}"] = np.stack([frame[name] for frame in frames])
    return episode
