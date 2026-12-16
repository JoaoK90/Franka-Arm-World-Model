"""MuJoCo model loader, inverse kinematics, state helpers, and smooth joint control."""
import time

import mujoco
import numpy as np

from sim.config import ARM_BODIES, GRIPPER_DOWN, MOVE_FRAC, SCENE_XML, TIP_OFFSET, X_RANGE, Y_RANGE


def load_model(scene_path=SCENE_XML, gravcomp=True):
    """Load the MuJoCo scene, optionally enabling gravity compensation on the Panda arm."""
    if not gravcomp:
        return mujoco.MjModel.from_xml_path(str(scene_path))

    spec = mujoco.MjSpec.from_file(str(scene_path))
    for body in spec.bodies:
        if body.name in ARM_BODIES:
            body.gravcomp = 1.0
    return spec.compile()


def tip_position(model, data):
    """Return the 3D world position of the gripper tip (between the fingertips)."""
    hand_id = model.body("hand").id
    return data.xpos[hand_id] + data.xmat[hand_id].reshape(3, 3) @ TIP_OFFSET


def block_yaw(model, data, body_name="red_block"):
    """Extract a body's yaw (rotation around world Z) in radians from its quaternion."""
    body_id = model.body(body_name).id
    w, x, y, z = data.xquat[body_id]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def set_block_pose(model, data, x, y, yaw=0.0, z=0.02, body_name="red_block"):
    """Place a free-joint block at (x, y, z) with the given yaw in radians."""
    body_id = model.body(body_name).id
    jnt_id = model.body_jntadr[body_id]
    adr = model.jnt_qposadr[jnt_id]
    data.qpos[adr : adr + 3] = [x, y, z]
    data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]


def get_state_6d(model, data, body_name="red_block"):
    """Return 6D tabletop state [ee_x, ee_y, block_x, block_y, cos(yaw), sin(yaw)]."""
    ee = tip_position(model, data)[:2]
    blk = data.body(body_name).xpos[:2]
    yaw = block_yaw(model, data, body_name=body_name)
    return np.array([ee[0], ee[1], blk[0], blk[1], np.cos(yaw), np.sin(yaw)], dtype=np.float32)


def set_goal_marker(model, data=None, goal_xy=None, visible=True, alpha=0.8):
    """Position and toggle visibility of the mocap goal_marker body."""
    body_id = model.body("goal_marker").id
    mocap_id = model.body_mocapid[body_id]
    geom_id = model.geom("goal_marker_geom").id
    if goal_xy is not None:
        pos = [float(goal_xy[0]), float(goal_xy[1]), 0.0015]
        model.body_pos[body_id] = pos
        if data is not None:
            data.mocap_pos[mocap_id] = pos
            data.mocap_quat[mocap_id] = [1.0, 0.0, 0.0, 0.0]
    model.geom_rgba[geom_id, 3] = alpha if visible else 0.0


def draw_goal_in_viewer(viewer, model, goal_xy, alpha=0.8):
    """Draw the goal disk as a viewer-only overlay (same size and color as the goal marker).

    Overlay geoms live in `viewer.user_scn`, which offscreen cameras never render, so the goal
    is visible on screen without leaking into a camera-based controller's input.
    """
    geom_id = model.geom("goal_marker_geom").id
    radius, half_height = model.geom_size[geom_id, :2]
    rgba = model.geom_rgba[geom_id].copy()
    rgba[3] = alpha
    with viewer.lock():
        scene = viewer.user_scn
        mujoco.mjv_initGeom(
            scene.geoms[0],
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([radius, half_height, 0.0]),
            np.array([goal_xy[0], goal_xy[1], half_height]),
            np.eye(3).flatten(),
            rgba.astype(np.float32),
        )
        scene.ngeom = 1


def draw_workspace_in_viewer(viewer, model, alpha=0.65):
    """Append the workspace border sites as viewer-only overlay geoms (never rendered to offscreen cameras)."""
    with viewer.lock():
        scene = viewer.user_scn
        for name in ("ws_x_min", "ws_x_max", "ws_y_min", "ws_y_max"):
            sid = model.site(name).id
            rgba = model.site_rgba[sid].copy()
            rgba[3] = alpha
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_BOX,
                model.site_size[sid].copy(),
                model.site_pos[sid].copy(),
                np.eye(3).flatten(),
                rgba.astype(np.float32),
            )
            scene.ngeom += 1


def get_goal_marker_xy(model, data, clamp_to_table=True):
    """Read the mocap goal_marker (x, y) position, keeping it flat inside the workspace."""
    mocap_id = model.body_mocapid[model.body("goal_marker").id]
    if clamp_to_table:
        data.mocap_pos[mocap_id, 0] = np.clip(data.mocap_pos[mocap_id, 0], *X_RANGE)
        data.mocap_pos[mocap_id, 1] = np.clip(data.mocap_pos[mocap_id, 1], *Y_RANGE)
        data.mocap_pos[mocap_id, 2] = 0.0015
        data.mocap_quat[mocap_id] = [1.0, 0.0, 0.0, 0.0]
    return data.mocap_pos[mocap_id, :2].astype(np.float32).copy()


def set_workspace_bounds_visible(model, visible=True, alpha=0.65):
    """Toggle visibility of the workspace boundary sites."""
    a = alpha if visible else 0.0
    for name in ("ws_x_min", "ws_x_max", "ws_y_min", "ws_y_max"):
        model.site_rgba[model.site(name).id, 3] = a


def solve_ik(model, data, target_pos, q_start, iters=200):
    """Damped least-squares IK for the 7 arm joints (3D position + gripper pointing down)."""
    hand_id = model.body("hand").id
    d = mujoco.MjData(model)
    d.qpos[:] = data.qpos
    d.qpos[:7] = q_start
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for _ in range(iters):
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        rot = d.xmat[hand_id].reshape(3, 3)
        tip = d.xpos[hand_id] + rot @ TIP_OFFSET
        pos_err = target_pos - tip
        rot_err = np.cross(rot[:, 2], GRIPPER_DOWN[:, 2])
        err = np.concatenate([pos_err, 0.5 * rot_err])
        if np.linalg.norm(pos_err) < 1e-4:
            break
        mujoco.mj_jac(model, d, jacp, jacr, tip, hand_id)
        jac = np.vstack([jacp[:, :7], jacr[:, :7]])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
        d.qpos[:7] = np.clip(d.qpos[:7] + dq, model.jnt_range[:7, 0], model.jnt_range[:7, 1])

    return d.qpos[:7].copy()


def move_joints_smooth(model, data, q_goal, duration, move_frac=MOVE_FRAC, viewer=None, step_counter=None):
    """Ramp joint targets smoothly from current ctrl to q_goal, then hold for the rest.

    Returns False if the interactive viewer window was closed, True otherwise.
    """
    q_from = data.ctrl[:7].copy()
    n_steps = round(duration / model.opt.timestep)
    move_steps = max(1, round(move_frac * n_steps))
    if step_counter is None:
        step_counter = [0]

    for i in range(n_steps):
        alpha = min(1.0, (i + 1) / move_steps)
        data.ctrl[:7] = q_from + alpha * (q_goal - q_from)
        mujoco.mj_step(model, data)
        step_counter[0] += 1
        if viewer is not None:
            if not viewer.is_running():
                return False
            if step_counter[0] % 8 == 0:
                viewer.sync()
                time.sleep(8 * model.opt.timestep)

    return True
