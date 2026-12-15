"""Spatial probe that reads world (x, y) positions out of DINOv2 patch tokens.

A probe is a measuring instrument, not part of the robot. It is used by:
    - the encoder test: how well do real tokens encode the block, the goal and the gripper?
    - DINO-WM evaluation: reading the block out of *predicted* tokens turns world-model
      errors in token space into centimeters;
    - visual MPC: a cost on positions read out of imagined tokens.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.device import get_device


class ConvProbe(nn.Module):
    """Maps (B, G*G, D) patch tokens to (B, out_dim) world coordinates.

    The same small layer first squeezes every token to a few channels. That keeps the grid
    layout, so the probe knows which cell is which. A small MLP then reads the flattened map;
    a purely linear head decodes the block about 1.4x worse on real pushing frames. The target
    normalization is stored in buffers, so `predict` returns meters.
    """

    def __init__(self, embed_dim, n_tokens, out_dim=2, bottleneck=32, hidden=256):
        super().__init__()
        self.config = {
            "embed_dim": embed_dim,
            "n_tokens": n_tokens,
            "out_dim": out_dim,
            "bottleneck": bottleneck,
            "hidden": hidden,
        }
        self.proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, bottleneck),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(n_tokens * bottleneck, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))
        self.register_buffer("y_mean", torch.zeros(out_dim))
        self.register_buffer("y_std", torch.ones(out_dim))

    def forward(self, tokens):
        """Normalized prediction (what the training loss compares)."""
        return self.head(self.proj(tokens).flatten(1))

    @torch.no_grad()
    def predict(self, tokens, batch_size=1024):
        """World coordinates in meters for (N, G*G, D) tokens (numpy or torch, any device, fp16 is fine).

        Runs in chunks of `batch_size` and returns a float32 tensor on the probe's device.
        """
        tokens = torch.as_tensor(tokens)
        device = self.y_mean.device
        chunks = [self(tokens[i:i + batch_size].to(device).float()) for i in range(0, len(tokens), batch_size)]
        return torch.cat(chunks) * self.y_std + self.y_mean


def train_conv_probe(feats, targets, device=None, steps=4000, batch_size=256, lr=3e-3, seed=0, **probe_kwargs):
    """Train a ConvProbe on (N, G*G, D) tokens -> (N, out_dim) targets; returns it in eval mode.

    `feats` (numpy or a CPU tensor, fp16 is fine) stays where it is. Each step moves one random
    mini-batch to the device, so the probe can train on every frame of the image dataset.
    `seed` fixes the initialization and the batch order without touching the caller's
    random state.
    """
    device = get_device(device)
    x = torch.as_tensor(feats)
    y = np.asarray(targets, dtype=np.float32)
    y_mean, y_std = y.mean(axis=0), y.std(axis=0).clip(min=1e-4)
    y_norm = torch.from_numpy((y - y_mean) / y_std)

    with torch.random.fork_rng(devices=[]):  # the weights are initialized on the CPU
        torch.manual_seed(seed)
        probe = ConvProbe(x.shape[2], x.shape[1], out_dim=y.shape[1], **probe_kwargs)
    probe.y_mean.copy_(torch.from_numpy(y_mean))
    probe.y_std.copy_(torch.from_numpy(y_std))
    probe.to(device)

    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    batch_gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(len(x), (batch_size,), generator=batch_gen)
        loss = F.mse_loss(probe(x[idx].to(device).float()), y_norm[idx].to(device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        sched.step()

    return probe.eval()


def fit_conv_probe(feats_train, y_train, feats_test, y_test, device=None, **train_kwargs):
    """Train on (feats_train, y_train); return (test RMSE in cm, test predictions as numpy)."""
    probe = train_conv_probe(feats_train, y_train, device=device, **train_kwargs)
    pred = probe.predict(feats_test).cpu().numpy()
    err_cm = 100.0 * np.linalg.norm(pred - np.asarray(y_test), axis=1)
    return float(np.sqrt(np.mean(err_cm ** 2))), pred


def save_probe(path, probe, meta=None):
    """Save weights, normalization and config, plus optional metadata (e.g. camera, token grid, errors)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": probe.state_dict(), "config": probe.config, "meta": meta or {}}, path)


def load_probe(path, device="cpu"):
    """Load a probe saved by `save_probe` -> (probe in eval mode on `device`, meta dict)."""
    payload = torch.load(path, map_location=device, weights_only=False)
    probe = ConvProbe(**payload["config"])
    probe.load_state_dict(payload["state_dict"])
    return probe.to(device).eval(), payload.get("meta", {})
