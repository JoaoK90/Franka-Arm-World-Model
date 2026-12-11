"""Scripted demo: the arm pushes the red block forward, then goes back.

Shows how to move the gripper to an (x, y, z) position with a small IK solver.
This is the same kind of action the world model will use later.

Usage (conda activate AI):
    python sim\\move_demo.py             (opens a window)
    python sim\\move_demo.py --headless  (no window, prints results)
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

SCENE = Path(__file__).resolve().parent / "franka_table.xml"
TIP_OFFSET = np.array([0.0, 0.0, 0.1034])  # from the "hand" body to between the fingertips
DOWN = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)  # gripper pointing down


def solve_ik(model, data, target_pos, q_start, iters=200):
    """Damped least-squares IK for the 7 arm joints (position + keep gripper pointing down)."""
    hand = model.body("hand").id
    d = mujoco.MjData(model)
    d.qpos[:] = data.qpos
    d.qpos[:7] = q_start
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)  # needed by mj_jac
        R = d.xmat[hand].reshape(3, 3)
        tip = d.xpos[hand] + R @ TIP_OFFSET
        pos_err = target_pos - tip
        # orientation error: rotate the hand's z axis toward world -z
        rot_err = np.cross(R[:, 2], DOWN[:, 2])
        err = np.concatenate([pos_err, 0.5 * rot_err])
        if np.linalg.norm(pos_err) < 1e-4:
            break
        mujoco.mj_jac(model, d, jacp, jacr, tip, hand)
        J = np.vstack([jacp[:, :7], jacr[:, :7]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        d.qpos[:7] += dq
        d.qpos[:7] = np.clip(d.qpos[:7], model.jnt_range[:7, 0], model.jnt_range[:7, 1])
    return d.qpos[:7].copy()


def main():
    headless = "--headless" in sys.argv
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    data.ctrl[7] = 0  # close the gripper (0 = closed, 255 = open)

    red = model.body("red_block").id
    mujoco.mj_forward(model, data)
    bx, by, _ = data.xpos[red]
    print(f"red block start: x={bx:.3f}  y={by:.3f}")

    # Waypoints for the gripper tip (x, y, z), each held for `seconds`
    waypoints = [
        ((bx - 0.10, by, 0.15), 1.5),   # above, behind the block
        ((bx - 0.10, by, 0.035), 1.5),  # down to the table
        ((bx + 0.08, by, 0.035), 3.0),  # push forward 18 cm (block moves ~10 cm)
        ((bx + 0.08, by, 0.15), 1.0),   # lift
        ((0.36, 0.0, 0.22), 2.0),       # back to the ready position
    ]

    viewer = None
    if not headless:
        viewer = mujoco.viewer.launch_passive(model, data)

    q = data.qpos[:7].copy()
    for target, seconds in waypoints:
        q_goal = solve_ik(model, data, np.array(target), q)
        q_from = data.ctrl[:7].copy()
        steps = int(seconds / model.opt.timestep)
        for i in range(steps):
            a = min(1.0, i / (0.7 * steps))       # move during 70% of the time, then hold
            data.ctrl[:7] = q_from + a * (q_goal - q_from)
            mujoco.mj_step(model, data)
            if viewer is not None:
                if not viewer.is_running():
                    return
                if i % 8 == 0:
                    viewer.sync()
                    time.sleep(8 * model.opt.timestep)
        q = q_goal
        print("End of waypoint")

    bx2, by2, _ = data.xpos[red]
    print(f"red block end:   x={bx2:.3f}  y={by2:.3f}  (moved {bx2 - bx:+.3f} m in x)")

    if viewer is not None:
        print("Done. Close the window to exit.")
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)


if __name__ == "__main__":
    main()
