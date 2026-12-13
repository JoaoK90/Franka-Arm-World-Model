"""Position-based MLP World Model for 2D tabletop block pushing.

State representation (6D):
    s_t = [ee_x, ee_y, block_x, block_y, cos(yaw), sin(yaw)]

Action representation (2D):
    a_t = [dx, dy]  (clipped Cartesian gripper-tip delta in meters)

The network predicts the state residual delta_s = s_{t+1} - s_t using normalized
inputs that include the relative gripper-to-block vector (block_xy - ee_xy),
and re-normalizes (cos(yaw), sin(yaw)) after every step for stable rollouts.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_DIM = 6
ACTION_DIM = 2
FEATURE_DIM = 10  # state (6) + rel_xy (2) + action (2)


def episode_to_arrays(ep):
    """Convert a loaded .npz episode into (states [T+1, 6], actions [T, 2]) float32 arrays."""
    ee_xy = ep["ee_pos"][:, :2].astype(np.float32)
    block_xy = ep["block_pos"].astype(np.float32)
    yaw = ep["block_yaw"].astype(np.float32)
    states = np.concatenate(
        [ee_xy, block_xy, np.cos(yaw)[:, None], np.sin(yaw)[:, None]],
        axis=-1,
    )
    actions = ep["actions"].astype(np.float32)
    return states, actions


def build_input_features(state, action):
    """Build 10D input features: [state(6), block_xy - ee_xy(2), action(2)]."""
    rel_xy = state[..., 2:4] - state[..., 0:2]
    return torch.cat([state, rel_xy, action], dim=-1)


class MLPWorldModel(nn.Module):
    """Residual MLP predicting next 6D tabletop state from (state, action)."""

    def __init__(self, hidden_dim=256, num_layers=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        layers = []
        in_dim = FEATURE_DIM
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.SiLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, STATE_DIM))
        self.net = nn.Sequential(*layers)

        # Normalization statistics (fitted on training split and saved in checkpoint)
        self.register_buffer("in_mean", torch.zeros(FEATURE_DIM))
        self.register_buffer("in_std", torch.ones(FEATURE_DIM))
        self.register_buffer("out_mean", torch.zeros(STATE_DIM))
        self.register_buffer("out_std", torch.ones(STATE_DIM))

    def set_normalizer(self, states, actions, next_states):
        """Fit input/output z-score normalization from training transitions (N, 6), (N, 2), (N, 6)."""
        with torch.no_grad():
            feats = build_input_features(states, actions)
            deltas = next_states - states
            self.in_mean.copy_(feats.mean(dim=0))
            self.in_std.copy_(feats.std(dim=0).clamp(min=1e-5))
            self.out_mean.copy_(deltas.mean(dim=0))
            self.out_std.copy_(deltas.std(dim=0).clamp(min=1e-5))

    def predict_delta_norm(self, state, action):
        """Predict normalized state residual (used directly for MSE training loss)."""
        feats = build_input_features(state, action)
        feats_norm = (feats - self.in_mean) / self.in_std
        return self.net(feats_norm)

    def predict_next(self, state, action):
        """Predict next state s_{t+1} for arbitrary leading batch dims (..., 6) & (..., 2)."""
        delta_norm = self.predict_delta_norm(state, action)
        delta = delta_norm * self.out_std + self.out_mean
        next_state = state + delta
        # Keep (cos(yaw), sin(yaw)) on the unit circle for multi-step stability
        cs = F.normalize(next_state[..., 4:6], dim=-1, eps=1e-6)
        return torch.cat([next_state[..., :4], cs], dim=-1)

    def rollout(self, state_0, actions):
        """Autoregressively roll out action sequences in parallel.

        Args:
            state_0: (..., 6) initial state(s)
            actions: (..., H, 2) sequence of H actions
        Returns:
            states:  (..., H + 1, 6) predicted trajectory including state_0
        """
        horizon = actions.shape[-2]
        traj = [state_0]
        cur = state_0
        for t in range(horizon):
            cur = self.predict_next(cur, actions[..., t, :])
            traj.append(cur)
        return torch.stack(traj, dim=-2)

    def save_checkpoint(self, path, extra_meta=None):
        """Save weights, hyperparameters, normalizer stats, and metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.state_dict(),
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "meta": extra_meta or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path, device="cpu"):
        """Load a saved MLPWorldModel and its metadata."""
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(
            hidden_dim=payload["hidden_dim"],
            num_layers=payload["num_layers"],
        ).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload.get("meta", {})
