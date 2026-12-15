"""DINO-WM latent world model: predicts the next frame's frozen DINOv2 patch tokens.

Input:  the patch tokens of the last H frames (z_{t-H+1} .. z_t), each paired with the action taken
        from that frame (a_{t-H+1} .. a_t).
Output: the next frame's tokens at every position (teacher forcing); the last position is z_{t+1}.

Each frame's G*G tokens get the frame's action embedding appended to every token, a spatial and a
temporal position embedding, and attend to tokens of the same and earlier frames only (frame-causal
mask). The head predicts a residual on z-scored tokens: z_{t+1} = z_t + f(.).

At the start of an episode, missing history is filled with copies of the first frame and zero actions;
`history_window` builds windows the same way for training, evaluation and planning.

With `proprio=True` each frame also gets the gripper's measured (x, y) position (proprioception: the
robot knows it from its joints), embedded like the action. In a rollout the future gripper positions
follow from the actions: p_{t+1} = clip(p_t + a_t) to the workspace, as the controller moves it.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sim.config import MAX_STEP, X_RANGE, Y_RANGE

WORKSPACE_LO = (X_RANGE[0], Y_RANGE[0])
WORKSPACE_HI = (X_RANGE[1], Y_RANGE[1])


def step_gripper(p, a):
    """Next gripper position(s) (..., 2) after action(s) `a`, clipped to the workspace."""
    lo = torch.tensor(WORKSPACE_LO, device=p.device, dtype=p.dtype)
    hi = torch.tensor(WORKSPACE_HI, device=p.device, dtype=p.dtype)
    return torch.minimum(torch.maximum(p + a, lo), hi)


def history_window(ep_start, t, history):
    """Frame indices (H,) and validity mask (H,) of the history ending at frame `ep_start + t`."""
    rel = np.arange(t - history + 1, t + 1)
    valid = rel >= 0
    return ep_start + np.maximum(rel, 0), valid


class TokenPredictor(nn.Module):
    """Frame-causal transformer over (history x tokens) predicting next-frame DINOv2 tokens."""

    def __init__(self, n_tokens=64, token_dim=384, history=3, d_model=384, depth=6, heads=6,
                 action_emb=32, dropout=0.1, proprio=False):
        super().__init__()
        self.config = dict(n_tokens=n_tokens, token_dim=token_dim, history=history, d_model=d_model,
                           depth=depth, heads=heads, action_emb=action_emb, dropout=dropout, proprio=proprio)
        self.n_tokens, self.history = n_tokens, history
        self.use_proprio = proprio

        self.action_mlp = nn.Sequential(nn.Linear(2, action_emb), nn.SiLU(), nn.Linear(action_emb, action_emb))
        in_dim = token_dim + action_emb
        if proprio:  # same width as the action embedding
            self.proprio_mlp = nn.Sequential(nn.Linear(2, action_emb), nn.SiLU(), nn.Linear(action_emb, action_emb))
            in_dim += action_emb
            lo, hi = torch.tensor(WORKSPACE_LO), torch.tensor(WORKSPACE_HI)
            self.register_buffer("proprio_center", (lo + hi) / 2, persistent=False)
            self.register_buffer("proprio_scale", (hi - lo) / 2, persistent=False)
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_space = nn.Parameter(torch.randn(1, 1, n_tokens, d_model) * 0.02)
        self.pos_time = nn.Parameter(torch.randn(1, history, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, token_dim)
        nn.init.zeros_(self.head.weight)  # start as the copy baseline
        nn.init.zeros_(self.head.bias)

        frame = torch.arange(history).repeat_interleave(n_tokens)
        self.register_buffer("attn_mask", frame[None, :] > frame[:, None], persistent=False)  # True = blocked
        self.register_buffer("token_mean", torch.zeros(token_dim))
        self.register_buffer("token_std", torch.ones(token_dim))

    def set_normalizer(self, mean, std):
        self.token_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.token_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp(min=1e-4))

    def normalize(self, tokens):
        return (tokens.float() - self.token_mean) / self.token_std

    def denormalize(self, z):
        return z * self.token_std + self.token_mean

    def forward(self, z, actions, proprio=None):
        """z: (B, H, N, D) normalized tokens; actions: (B, H, 2) in meters; proprio: (B, H, 2) gripper (x, y)
        in meters, needed when the model was built with proprio=True -> (B, H, N, D) next-frame z."""
        b, h, n, d = z.shape
        parts = [z, self.action_mlp(actions / MAX_STEP)[:, :, None, :].expand(-1, -1, n, -1)]
        if self.use_proprio:
            if proprio is None:
                raise ValueError("this model takes the gripper position (proprio) of every history frame")
            p = (proprio - self.proprio_center) / self.proprio_scale
            parts.append(self.proprio_mlp(p.to(z.dtype))[:, :, None, :].expand(-1, -1, n, -1))
        x = self.in_proj(torch.cat(parts, dim=-1)) + self.pos_space + self.pos_time[:, :h]
        x = self.blocks(x.reshape(b, h * n, -1), mask=self.attn_mask[: h * n, : h * n])
        delta = self.head(self.norm(x)).reshape(b, h, n, d)
        return z + delta

    @torch.no_grad()
    def rollout(self, z_hist, a_hist, actions, p_hist=None):
        """Autoregressive rollout in normalized token space.

        Args:
            z_hist:  (B, H, N, D) history, last frame = current frame
            a_hist:  (B, H - 1, 2) actions taken between the history frames
            actions: (B, K, 2) actions to execute from the current frame
            p_hist:  (B, H, 2) gripper positions of the history frames (proprio models only); the
                     imagined frames' positions follow from the actions (step_gripper)
        Returns:
            (B, K, N, D) predicted normalized tokens for the next K frames
        """
        preds = []
        for k in range(actions.shape[1]):
            a_in = torch.cat([a_hist, actions[:, k : k + 1]], dim=1)
            z_next = self(z_hist, a_in, p_hist)[:, -1]
            preds.append(z_next)
            z_hist = torch.cat([z_hist[:, 1:], z_next[:, None]], dim=1)
            a_hist = a_in[:, 1:]
            if p_hist is not None:
                p_next = step_gripper(p_hist[:, -1], actions[:, k])
                p_hist = torch.cat([p_hist[:, 1:], p_next[:, None]], dim=1)
        return torch.stack(preds, dim=1)

    def save_checkpoint(self, path, extra_meta=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "config": self.config, "meta": extra_meta or {}}, path)

    @classmethod
    def load_checkpoint(cls, path, device="cpu"):
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(**payload["config"]).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload.get("meta", {})
