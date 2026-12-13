"""Scripted demo: the Franka arm pushes the red block forward, then returns to ready.

Usage:
    python scripts/demos/move_demo.py             (opens a window)
    python scripts/demos/move_demo.py --headless  (no window, prints results)
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import mujoco.viewer
import numpy as np

from sim.config import TIP_Z
from sim.robot import load_model, move_joints_smooth, solve_ik


def main():
    parser = argparse.ArgumentParser(description="Scripted block-pushing demo.")
    parser.add_argument("--headless", action="store_true", help="run without viewer")
    args = parser.parse_args()

    model = load_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    data.ctrl[7] = 0  # close gripper

    red_id = model.body("red_block").id
    mujoco.mj_forward(model, data)
    bx, by, _ = data.xpos[red_id]
    print(f"red block start: x={bx:.3f}  y={by:.3f}")

    waypoints = [
        ((bx - 0.10, by, 0.15), 1.5),   # above, behind the block
        ((bx - 0.10, by, TIP_Z), 1.5),  # down to pushing height
        ((bx + 0.08, by, TIP_Z), 3.0),  # push forward 18 cm
        ((bx + 0.08, by, 0.15), 1.0),   # lift
        ((0.36, 0.0, 0.22), 2.0),       # back to ready pose
    ]

    viewer = None if args.headless else mujoco.viewer.launch_passive(model, data)
    step_counter = [0]

    try:
        q = data.qpos[:7].copy()
        for target, seconds in waypoints:
            q_goal = solve_ik(model, data, np.array(target), q)
            if not move_joints_smooth(model, data, q_goal, seconds, 0.7, viewer, step_counter):
                return
            q = q_goal
            print("End of waypoint")

        bx2, by2, _ = data.xpos[red_id]
        print(f"red block end:   x={bx2:.3f}  y={by2:.3f}  (moved {bx2 - bx:+.3f} m in x)")

        if viewer is not None:
            print("Done. Close the window to exit.")
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(model.opt.timestep)
    finally:
        if viewer is not None and viewer.is_running():
            viewer.close()


if __name__ == "__main__":
    main()
