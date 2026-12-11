"""Random exploration: the gripper wanders over the table with small random moves.

Action = (dx, dy): move the gripper tip a few cm, at a fixed height, every 0.1 s.
This is the action the world model will learn and the planner will use.

Usage:
    python sim\\explore.py             (opens a window)
    python sim\\explore.py --headless  (no window, prints results)
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from move_demo import TIP_OFFSET, solve_ik

SCENE = Path(__file__).resolve().parent / "franka_table.xml"

N_ACTIONS = 500          # actions in one episode
ACTION_DT = 1         # seconds per action (1 Hz)
MAX_STEP = 0.2         # biggest move per action, in meters (20 cm)
TIP_Z = 0.035           # gripper height while pushing (fingertips at block height)
X_RANGE = (0.40, 0.80)  # workspace box seen by the overhead camera
Y_RANGE = (-0.25, 0.25)
OBJECTS = ["red_block", "green_block", "yellow_cup"]


def tip_position(model, data):
    hand = model.body("hand").id
    return data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ TIP_OFFSET


def main():
    headless = "--headless" in sys.argv
    rng = np.random.default_rng(seed=0)  # change the seed to get a different episode

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    data.ctrl[7] = 0  # close the gripper
    mujoco.mj_forward(model, data)
    objects_start = {name: data.body(name).xpos.copy() for name in OBJECTS}

    viewer = None if headless else mujoco.viewer.launch_passive(model, data)

    def run(n_steps):
        """Step the physics; returns False if the window was closed."""
        for i in range(n_steps):
            mujoco.mj_step(model, data)
            if viewer is not None:
                if not viewer.is_running():
                    return False
                if i % 8 == 0:
                    viewer.sync()
                    time.sleep(8 * model.opt.timestep)
        return True

    # 1) Lower the gripper next to a random object, smoothly (like move_demo).
    #    A random walk only covers ~8 cm in 50 actions, so starting far away would never touch anything.
    obj = objects_start[rng.choice(OBJECTS)]
    angle = rng.uniform(0, 2 * np.pi)
    target = np.array([obj[0] + 0.06 * np.cos(angle), obj[1] + 0.06 * np.sin(angle), TIP_Z])
    target[0] = np.clip(target[0], *X_RANGE)
    target[1] = np.clip(target[1], *Y_RANGE)
    q_from = data.ctrl[:7].copy()
    q = solve_ik(model, data, target, data.qpos[:7].copy())
    steps = int(2.0 / model.opt.timestep)
    for i in range(steps):
        data.ctrl[:7] = q_from + min(1.0, i / (0.7 * steps)) * (q - q_from)
        if not run(1):
            return

    # 2) Random actions
    steps_per_action = round(ACTION_DT / model.opt.timestep)  # 0.1 / 0.002 = 50
    errors = []
    for k in range(N_ACTIONS):
        action = rng.uniform(-MAX_STEP, MAX_STEP, size=2)      # (dx, dy)
        target[:2] += action
        target[0] = np.clip(target[0], *X_RANGE)
        target[1] = np.clip(target[1], *Y_RANGE)

        q = solve_ik(model, data, target, q)
        data.ctrl[:7] = q
        if not run(steps_per_action):
            return

        err = np.linalg.norm(tip_position(model, data) - target)
        errors.append(err)
        if k % 10 == 0:
            print(f"action {k:2d}: dx={action[0]:+.3f} dy={action[1]:+.3f}  "
                  f"target=({target[0]:.3f}, {target[1]:.3f})  tip error={1000 * err:.1f} mm")

    print(f"\ntip error: mean {1000 * np.mean(errors):.1f} mm, max {1000 * np.max(errors):.1f} mm")
    for name in OBJECTS:
        moved = np.linalg.norm(data.body(name).xpos[:2] - objects_start[name][:2])
        print(f"{name:12s} moved {100 * moved:.1f} cm")

    if viewer is not None:
        print("Done. Close the window to exit.")
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)


if __name__ == "__main__":
    main()
