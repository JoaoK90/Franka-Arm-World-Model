"""Visual MPC with DINO-WM: front-camera frames -> frozen DINOv2 tokens -> CEM in token space.

The controller never reads positions from MuJoCo. Each step it renders the front camera, encodes
the frame and plans with the TokenPredictor; the goal is an image of the block at the goal. Only the
benchmark itself uses the true block position, to judge success.

The planner's state is one flat vector per CEM sample: the z-scored token history (H, N, D) followed
by the actions taken between those frames (H-1, 2). CEMPlanner and planning.mpc.MPCAgent work on it
unchanged:

    wm = TokenWorldModel(predictor)
    observer = VisualObserver(rig, encoder, wm)
    agent = MPCAgent(planner, wm, surprise_fn=probe_block_surprise(probe, wm), ...)
"""
import mujoco
import numpy as np
import torch

from planning.costs import make_probe_push_cost, make_token_goal_cost
from sim.config import TIP_Z, VISION_CAMERA, X_RANGE, Y_RANGE
from sim.robot import set_block_pose, solve_ik

VISUAL_COSTS = ("token", "probe", "contact")
GOAL_ARM_POSES = ("behind", "start")

# "contact" cost: imagined block motion only counts near the gripper (planning.costs.gate_block_motion).
# Pushing steps in the data start with the gripper < 7 cm from the block; 8 cm leaves room for probe error.
CONTACT_RADIUS = 0.08


class TokenWorldModel:
    """`rollout` / `predict_next` for CEMPlanner and MPCAgent, on packed token-history states."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.history = predictor.history
        self.frame_shape = (predictor.n_tokens, predictor.config["token_dim"])
        self.n_z = self.history * self.frame_shape[0] * self.frame_shape[1]

    def pack(self, z_hist, a_hist):
        """(H, N, D) token history and (H-1, 2) actions -> flat state."""
        return torch.cat([z_hist.flatten(), a_hist.flatten()])

    def unpack(self, states):
        """(S, n) flat states -> token histories (S, H, N, D) and actions (S, H-1, 2)."""
        s = states.shape[0]
        return (states[:, : self.n_z].reshape(s, self.history, *self.frame_shape),
                states[:, self.n_z :].reshape(s, self.history - 1, 2))

    def newest_frame(self, state):
        """The current frame's z-scored tokens (N, D) of one flat state."""
        return self.unpack(state[None])[0][0, -1]

    @torch.no_grad()
    def rollout(self, states, actions):
        """(S, n), (S, K, 2) -> (S, K+1, N, D) z-scored tokens: the current frame, then K imagined frames."""
        z_hist, a_hist = self.unpack(states)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=states.is_cuda):
            future = self.predictor.rollout(z_hist, a_hist, actions).float()
        return torch.cat([z_hist[:, -1:], future], dim=1)

    @torch.no_grad()
    def predict_next(self, state, action):
        """The flat state the model expects after executing `action` (2,) from `state`."""
        z_hist, a_hist = self.unpack(state[None])
        a_in = torch.cat([a_hist, action.view(1, 1, 2)], dim=1)
        z_next = self.predictor(z_hist, a_in)[:, -1]
        return self.pack(torch.cat([z_hist[0, 1:], z_next]), a_in[0, 1:])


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
        self.last_image = None

    def encode(self, image):
        """(224, 224, 3) uint8 frame -> (N, D) z-scored tokens on the planning device."""
        tokens = self.encoder.encode_images(image[None], crop=None).to(self.device)
        return self.wm.predictor.normalize(tokens)[0]

    def __call__(self, env):
        self.last_image = self.rig.capture(env.data)[self.camera]
        z = self.encode(self.last_image)
        if self.z_hist is None:
            self.z_hist = z[None].repeat(self.wm.history, 1, 1)
            self.a_hist = torch.zeros(self.wm.history - 1, 2, device=self.device)
        else:
            a = torch.as_tensor(env.last_action, dtype=torch.float32, device=self.device)
            self.z_hist = torch.cat([self.z_hist[1:], z[None]])
            self.a_hist = torch.cat([self.a_hist, a[None]])[1:]  # keeps H-1 actions, also for H = 1
        return self.wm.pack(self.z_hist, self.a_hist)


def probe_block_surprise(probe, wm):
    """Surprise = block jump (m) between the observed and the predicted frame, as read by the probe."""
    def surprise(state, expected):
        frames = torch.stack([wm.newest_frame(state), wm.newest_frame(expected)])
        blocks = probe.predict(wm.predictor.denormalize(frames))[:, 2:4]
        return float(torch.linalg.norm(blocks[0] - blocks[1]))

    return surprise


def render_goal_image(model, data, rig, task, q, arm_pose="behind", camera=VISION_CAMERA):
    """Render the goal image: the current scene (`data`, arm at joint config `q`) with the block at the goal.

    "behind": the gripper stands just behind the block at the goal, on the side it pushes from, as
              right after a straight push. "start": the gripper stays where it is.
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
        tip = np.clip(goal_xy - 0.045 * push_dir, [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])
        g.qpos[:7] = solve_ik(model, g, np.array([tip[0], tip[1], TIP_Z]), q)
    mujoco.mj_forward(model, g)
    return rig.capture(g)[camera]


def make_visual_cost(name, goal_z, probe=None, predictor=None, goal_xy=None, ee_shaping=0.15):
    """Cost for one task. Returns (cost_fn, goal position used by the cost or None).

    "token":   token distance to the goal image (pure DINO-WM, no probe).
    "probe":   the position cost of the MLP benchmark (planning.cem.make_position_push_cost) on
               (ee, block) positions the probe reads out of the imagined frames. The goal position is
               read out of the goal image by the probe, unless `goal_xy` is given.
    "contact": "probe" with the contact prior: imagined block motion only counts near the gripper.
    """
    if name == "token":
        return make_token_goal_cost(goal_z), None
    if name not in VISUAL_COSTS:
        raise ValueError(f"unknown visual cost {name!r}; expected one of {VISUAL_COSTS}")
    if goal_xy is None:
        goal_xy = probe.predict(predictor.denormalize(goal_z[None]))[0, 2:4]
    goal_xy = torch.as_tensor(goal_xy, dtype=torch.float32)
    contact_radius = CONTACT_RADIUS if name == "contact" else None
    cost = make_probe_push_cost(probe, predictor, goal_xy, contact_radius=contact_radius, ee_shaping=ee_shaping)
    return cost, goal_xy.cpu().numpy()
