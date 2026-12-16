"""Visual MPC with DINO-WM: front-camera frames -> frozen DINOv2 tokens -> CEM in token space.

The controller never reads positions from MuJoCo. Each step it renders the front camera, encodes
the frame and plans with the TokenPredictor; the goal is an image of the block at the goal. Only the
benchmark itself uses the true block position, to judge success.

The planner's state is one flat vector per CEM sample: the z-scored token history (H, N, D) followed
by the actions taken between those frames (H-1, 2) and, for models that take proprioception, the
gripper positions of the history frames (H, 2). CEMPlanner and planning.mpc.MPCAgent work on it
unchanged:

    wm = TokenWorldModel(predictor)
    observer = VisualObserver(rig, encoder, wm)
    agent = MPCAgent(planner, wm, surprise_fn=probe_block_surprise(probe, wm), ...)
"""
import mujoco
import numpy as np
import torch

from models.device import amp_dtype
from models.dino_wm import step_gripper
from planning.costs import block_token_weights, make_probe_push_cost, make_token_goal_cost
from sim.camera import image_to_table, red_block_mask
from sim.config import ARM_GEOM_GROUP, CAM_HEIGHT, CAM_WIDTH, PARK_XY, TIP_Z, VISION_CAMERA, X_RANGE, Y_RANGE
from sim.robot import set_block_pose, solve_ik

VISUAL_COSTS = ("token", "weighted", "probe", "contact")
GOAL_ARM_POSES = ("behind", "start", "park")
BLOCK_CENTER_Z = 0.02      # m: red-pixel centroids are back-projected onto the plane of the block's center
GOAL_MIN_RED_PIXELS = 30   # below this in every goal image, the goal is read by the probe instead
GOAL_TIP_OFFSET = 0.045    # m from the block center to the gripper tip in a "behind" goal image
GOAL_MIN_VISIBLE = 0.8     # share of the block a "behind" goal image must show (render_goal_image)
GOAL_SPOTS_DEG = (0, 45, -45, 90, -90, 135, -135, 180)  # gripper spots around the block, 0 = behind
WEIGHT_FLOOR = 0.02       # "weighted" cost: weight of the tokens away from the block

# "contact" cost: imagined block motion only counts near the gripper (planning.costs.gate_block_motion).
# Pushing steps in the data start with the gripper < 7 cm from the block; 8 cm leaves room for probe error.
CONTACT_RADIUS = 0.08


class TokenWorldModel:
    """`rollout` / `predict_next` for CEMPlanner and MPCAgent, on packed token-history states."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.history = predictor.history
        self.use_proprio = getattr(predictor, "use_proprio", False)
        self.frame_shape = (predictor.n_tokens, predictor.config["token_dim"])
        self.n_z = self.history * self.frame_shape[0] * self.frame_shape[1]
        self.n_a = 2 * (self.history - 1)
        self.gripper_xy = None  # current commanded gripper (x, y), set by VisualObserver (proprioception)

    def pack(self, z_hist, a_hist, p_hist=None):
        """(H, N, D) token history, (H-1, 2) actions and, for proprio models, (H, 2) gripper positions -> flat state."""
        parts = [z_hist.flatten(), a_hist.flatten()]
        if self.use_proprio:
            parts.append(p_hist.flatten())
        return torch.cat(parts)

    def unpack(self, states):
        """(S, n) flat states -> token histories (S, H, N, D), actions (S, H-1, 2), gripper positions (S, H, 2) or None."""
        s = states.shape[0]
        z_hist = states[:, : self.n_z].reshape(s, self.history, *self.frame_shape)
        a_hist = states[:, self.n_z : self.n_z + self.n_a].reshape(s, self.history - 1, 2)
        p_hist = states[:, self.n_z + self.n_a :].reshape(s, self.history, 2) if self.use_proprio else None
        return z_hist, a_hist, p_hist

    def newest_frame(self, state):
        """The current frame's z-scored tokens (N, D) of one flat state."""
        return self.unpack(state[None])[0][0, -1]

    @torch.no_grad()
    def rollout(self, states, actions):
        """(S, n), (S, K, 2) -> (S, K+1, N, D) z-scored tokens: the current frame, then K imagined frames."""
        z_hist, a_hist, p_hist = self.unpack(states)
        with torch.autocast("cuda", dtype=amp_dtype(states.device), enabled=states.is_cuda):
            future = self.predictor.rollout(z_hist, a_hist, actions, p_hist).float()
        return torch.cat([z_hist[:, -1:], future], dim=1)

    @torch.no_grad()
    def predict_next(self, state, action):
        """The flat state the model expects after executing `action` (2,) from `state`."""
        z_hist, a_hist, p_hist = self.unpack(state[None])
        a_in = torch.cat([a_hist, action.view(1, 1, 2)], dim=1)
        z_next = self.predictor(z_hist, a_in, p_hist)[:, -1]
        p_next = None
        if p_hist is not None:
            p_next = torch.cat([p_hist[0, 1:], step_gripper(p_hist[0, -1], action)[None]])
        return self.pack(torch.cat([z_hist[0, 1:], z_next]), a_in[0, 1:], p_next)


class VisualObserver:
    """Render the front camera, encode the frame, and return the flat token-history state.

    At the start of a trial the history is filled with copies of the first frame and zero actions,
    the same rule the world model was trained with (models.dino_wm.history_window).
    """

    def __init__(self, rig, encoder, wm, camera=VISION_CAMERA):
        self.rig = rig
        self.encoder = encoder
        self.wm = wm
        self.camera = camera
        self.device = wm.predictor.token_mean.device
        self.reset()

    def reset(self):
        self.z_hist = None
        self.a_hist = None
        self.p_hist = None
        self.last_image = None

    def encode(self, image):
        """(224, 224, 3) uint8 frame -> (N, D) z-scored tokens on the planning device."""
        tokens = self.encoder.encode_images(image[None], crop=None).to(self.device)
        return self.wm.predictor.normalize(tokens)[0]

    def __call__(self, env):
        self.last_image = self.rig.capture(env.data)[self.camera]
        z = self.encode(self.last_image)
        # Proprioception, known from the robot's own joints: the measured gripper position (the input of
        # proprio models, as recorded in the datasets) and the commanded one (the base of the kinematic
        # gripper trajectory in the costs). Only the first two entries of the 6D state are read.
        p = torch.as_tensor(env.state_6d()[:2], dtype=torch.float32, device=self.device)
        self.wm.gripper_xy = torch.as_tensor(env.target[:2], dtype=torch.float32, device=self.device)
        if self.z_hist is None:
            self.z_hist = z[None].repeat(self.wm.history, 1, 1)
            self.a_hist = torch.zeros(self.wm.history - 1, 2, device=self.device)
            self.p_hist = p[None].repeat(self.wm.history, 1)
        else:
            a = torch.as_tensor(env.last_action, dtype=torch.float32, device=self.device)
            self.z_hist = torch.cat([self.z_hist[1:], z[None]])
            self.a_hist = torch.cat([self.a_hist, a[None]])[1:]  # keeps H-1 actions, also for H = 1
            self.p_hist = torch.cat([self.p_hist[1:], p[None]])
        return self.wm.pack(self.z_hist, self.a_hist, self.p_hist)


def probe_block_surprise(probe, wm):
    """Surprise = block jump (m) between the observed and the predicted frame, as read by the probe."""
    def surprise(state, expected):
        frames = torch.stack([wm.newest_frame(state), wm.newest_frame(expected)])
        blocks = probe.predict(wm.predictor.denormalize(frames))[:, 2:4]
        return float(torch.linalg.norm(blocks[0] - blocks[1]))

    return surprise


def block_visible_fraction(model, data, renderer, camera, crop):
    """Share of the block's pixels in `camera`'s crop that the arm leaves visible.

    `renderer` must have segmentation rendering enabled; `data` must be after mj_forward.
    """
    block_geom = model.body_geomadr[model.body("red_block").id]
    pixels = []
    for show_arm in (True, False):
        option = mujoco.MjvOption()
        option.geomgroup[ARM_GEOM_GROUP] = int(show_arm)
        renderer.update_scene(data, camera=camera, scene_option=option)
        y0, y1, x0, x1 = crop
        seg = renderer.render()[y0:y1, x0:x1]
        pixels.append(int(np.sum((seg[..., 0] == block_geom) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))))
    return pixels[0] / pixels[1] if pixels[1] else 0.0


def render_goal_image(model, data, rig, task, q, arm_pose="behind", camera=VISION_CAMERA):
    """Render the goal image: the current scene (`data`, arm at joint config `q`) with the block at the goal.

    "behind": the gripper stands just behind the block at the goal, on the side it pushes from, as
              right after a straight push. If the arm would hide the block from the camera there (pushes
              away from the camera), it stands at the nearest spot around the block that leaves at least
              GOAL_MIN_VISIBLE of the block in view: a goal image must show where the block goes.
    "start":  the gripper stays where it is.
    "park":   the gripper at the fixed parking spot PARK_XY, out of the way.
    Uses a scratch MjData, so `data` is not touched.
    """
    if arm_pose not in GOAL_ARM_POSES:
        raise ValueError(f"unknown goal arm pose {arm_pose!r}; expected one of {GOAL_ARM_POSES}")
    (bx, by, byaw), goal_xy, _ = task
    g = mujoco.MjData(model)
    g.qpos[:] = data.qpos
    set_block_pose(model, g, float(goal_xy[0]), float(goal_xy[1]), byaw)
    if arm_pose == "behind":
        push_dir = (goal_xy - np.array([bx, by])) / np.linalg.norm(goal_xy - np.array([bx, by]))
        seg = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
        seg.enable_segmentation_rendering()
        try:
            best = (-1.0, None)
            for deg in GOAL_SPOTS_DEG:  # spots around the block, nearest to "behind" first
                c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
                d = np.array([c * push_dir[0] - s * push_dir[1], s * push_dir[0] + c * push_dir[1]])
                tip = np.clip(goal_xy - GOAL_TIP_OFFSET * d, [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])
                g.qpos[:7] = solve_ik(model, g, np.array([tip[0], tip[1], TIP_Z]), q)
                mujoco.mj_forward(model, g)
                visible = block_visible_fraction(model, g, seg, camera, rig.cameras[camera])
                if visible > best[0]:
                    best = (visible, g.qpos[:7].copy())
                if visible >= GOAL_MIN_VISIBLE:
                    break
        finally:
            seg.close()
        g.qpos[:7] = best[1]
    elif arm_pose == "park":
        g.qpos[:7] = solve_ik(model, g, np.array([PARK_XY[0], PARK_XY[1], TIP_Z]), q)
    mujoco.mj_forward(model, g)
    return rig.capture(g)[camera]


def read_goal_from_pixels(model, data, rig, task, q, camera=VISION_CAMERA):
    """Goal position (x, y) read out of goal images by the red-pixel detector, or None if the block is hidden.

    Renders the goal scene with the arm parked and with the arm left at its start pose, keeps the image
    that shows the most of the block, and back-projects the centroid of its red pixels onto the plane of
    the block's center with the known camera (sim.camera.image_to_table). No learned model and no
    position label is involved. Returns (xy or None, number of red pixels used).
    """
    best_count, best_uv = 0, None
    for pose in ("park", "start"):
        mask = red_block_mask(render_goal_image(model, data, rig, task, q, pose, camera))
        if mask.sum() > best_count:
            vs, us = np.nonzero(mask)
            best_count, best_uv = int(mask.sum()), np.array([[us.mean(), vs.mean()]])
    if best_count < GOAL_MIN_RED_PIXELS:
        return None, best_count
    xy = image_to_table(model, data, camera, best_uv, z=BLOCK_CENTER_Z, crop=rig.cameras[camera])[0]
    return xy, best_count


def goal_token_weights(model, data, rig, observer, task, q, floor=WEIGHT_FLOOR, camera=VISION_CAMERA):
    """Per-token weights (N,) for the "weighted" cost, from the scene as it is now (the start of a task).

    The current frame and the goal image with the arm left where it is differ only in the block, so the
    tokens that change between them mark where the block is and where it must go (planning.costs).
    """
    z_now = observer.encode(rig.capture(data)[camera])
    z_goal_arm_start = observer.encode(render_goal_image(model, data, rig, task, q, "start", camera))
    return block_token_weights(z_now, z_goal_arm_start, floor)


def make_visual_cost(name, goal_z, probe=None, predictor=None, goal_xy=None, ee_shaping=0.15, token_weights=None,
                     gripper_source=None):
    """Cost for one task. Returns (cost_fn, goal position used by the cost or None).

    "token":   token distance to the goal image (pure DINO-WM, no probe).
    "weighted": the same distance weighted per token by `token_weights` (goal_token_weights).
    "probe":   the position cost of the MLP benchmark (planning.cem.make_position_push_cost) on
               (ee, block) positions the probe reads out of the imagined frames. The goal position is
               read out of the goal image by the probe, unless `goal_xy` is given (e.g. from
               read_goal_from_pixels). With `gripper_source` (callable -> current commanded gripper
               (x, y)), the gripper positions come from kinematics instead of the probe.
    "contact": "probe" with the contact prior: imagined block motion only counts near the gripper.
    """
    if name == "token":
        return make_token_goal_cost(goal_z), None
    if name == "weighted":
        if token_weights is None:
            raise ValueError('the "weighted" cost needs token_weights (goal_token_weights)')
        return make_token_goal_cost(goal_z, weights=token_weights), None
    if name not in VISUAL_COSTS:
        raise ValueError(f"unknown visual cost {name!r}; expected one of {VISUAL_COSTS}")
    if goal_xy is None:
        goal_xy = probe.predict(predictor.denormalize(goal_z[None]))[0, 2:4]
    goal_xy = torch.as_tensor(goal_xy, dtype=torch.float32)
    contact_radius = CONTACT_RADIUS if name == "contact" else None
    cost = make_probe_push_cost(probe, predictor, goal_xy, contact_radius=contact_radius,
                                gripper_source=gripper_source, ee_shaping=ee_shaping)
    return cost, goal_xy.cpu().numpy()
