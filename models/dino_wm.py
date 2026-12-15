"""DINO-WM latent world model: predicts the next frame's frozen DINOv2 patch tokens.

Input:  the patch tokens of the last H frames (z_{t-H+1} .. z_t), each paired with the action taken
        from that frame (a_{t-H+1} .. a_t).
Output: the next frame's tokens at every position (teacher forcing); the last position is z_{t+1}.

Each frame's G*G tokens get the frame's action embedding appended to every token, a spatial and a
temporal position embedding, and attend to tokens of the same and earlier frames only (frame-causal
mask). The head predicts a residual on z-scored tokens: z_{t+1} = z_t + f(.).

At the start of an episode, missing history is filled with copies of the first frame and zero actions;
`history_window` builds windows the same way for training, evaluation and planning.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sim.config import MAX_STEP


def history_window(ep_start, t, history):
    """Frame indices (H,) and validity mask (H,) of the history ending at frame `ep_start + t`."""
    rel = np.arange(t - history + 1, t + 1)
    valid = rel >= 0
    return ep_start + np.maximum(rel, 0), valid


class TokenPredictor(nn.Module):
    """Frame-causal transformer over (history x tokens) predicting next-frame DINOv2 tokens."""

    def __init__(self, n_tokens=64, token_dim=384, history=3, d_model=384, depth=6, heads=6,
                 action_emb=32, dropout=0.1):
        super().__init__()
        self.config = dict(n_tokens=n_tokens, token_dim=token_dim, history=history, d_model=d_model,
                           depth=depth, heads=heads, action_emb=action_emb, dropout=dropout)
        self.n_tokens, self.history = n_tokens, history

        self.action_mlp = nn.Sequential(nn.Linear(2, action_emb), nn.SiLU(), nn.Linear(action_emb, action_emb))
        self.in_proj = nn.Linear(token_dim + action_emb, d_model)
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

    def forward(self, z, actions):
        """z: (B, H, N, D) normalized tokens; actions: (B, H, 2) in meters -> (B, H, N, D) next-frame z."""
        b, h, n, d = z.shape
        a = self.action_mlp(actions / MAX_STEP)[:, :, None, :].expand(-1, -1, n, -1)
        x = self.in_proj(torch.cat([z, a], dim=-1)) + self.pos_space + self.pos_time[:, :h]
        x = self.blocks(x.reshape(b, h * n, -1), mask=self.attn_mask[: h * n, : h * n])
        delta = self.head(self.norm(x)).reshape(b, h, n, d)
        return z + delta

    @torch.no_grad()
    def rollout(self, z_hist, a_hist, actions):
        """Autoregressive rollout in normalized token space.

        Args:
            z_hist:  (B, H, N, D) history, last frame = current frame
            a_hist:  (B, H - 1, 2) actions taken between the history frames
            actions: (B, K, 2) actions to execute from the current frame
        Returns:
            (B, K, N, D) predicted normalized tokens for the next K frames
        """
        preds = []
        for k in range(actions.shape[1]):
            a_in = torch.cat([a_hist, actions[:, k : k + 1]], dim=1)
            z_next = self(z_hist, a_in)[:, -1]
            preds.append(z_next)
            z_hist = torch.cat([z_hist[:, 1:], z_next[:, None]], dim=1)
            a_hist = a_in[:, 1:]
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
