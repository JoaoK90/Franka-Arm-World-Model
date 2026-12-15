"""Token decoder: maps one frame's DINOv2 patch tokens back to an RGB image.

It exists to look at what DINO-WM imagines: the world model predicts tokens, never pixels, so decoding
its imagined tokens shows the scene it expects. The decoder is trained on its own, on frozen tokens
and the camera frames they came from (scripts/train/train_decoder.py); it plays no part in training
or planning. 8x8 pooled tokens keep the scene's layout but little texture, so decoded frames are
blurry: the arm and the block are recognizable, fine edges are not.

Architecture: each token is normalized and projected to `width` channels, the 8x8 grid is reshaped
into a feature map (the encoder's row-major order) and upsampled by 2 until `out_size`, with two
3x3 convolutions per scale.
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.SiLU())


class TokenDecoder(nn.Module):
    """(B, G*G, D) raw DINOv2 tokens -> (B, 3, out_size, out_size) RGB in [0, 1]."""

    def __init__(self, n_tokens=64, token_dim=384, out_size=128, width=256, min_width=32):
        super().__init__()
        grid = int(round(math.sqrt(n_tokens)))
        n_up = int(round(math.log2(out_size / grid)))
        if grid * grid != n_tokens or grid * 2 ** n_up != out_size:
            raise ValueError(f"out_size {out_size} must be the token grid {grid} times a power of 2")
        self.config = dict(n_tokens=n_tokens, token_dim=token_dim, out_size=out_size, width=width,
                           min_width=min_width)
        self.grid = grid
        self.inp = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, width))
        layers, ch = [conv_block(width, width)], width
        for _ in range(n_up):
            out = max(ch // 2, min_width)
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), conv_block(ch, out), conv_block(out, out)]
            ch = out
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv2d(ch, 3, 3, padding=1)
        self.register_buffer("token_mean", torch.zeros(token_dim))
        self.register_buffer("token_std", torch.ones(token_dim))

    def set_normalizer(self, mean, std):
        self.token_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.token_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp(min=1e-4))

    def forward(self, tokens):
        x = self.inp((tokens.float() - self.token_mean) / self.token_std)  # (B, N, W)
        x = x.transpose(1, 2).reshape(x.shape[0], -1, self.grid, self.grid)
        return torch.sigmoid(self.out(self.body(x)))

    @torch.no_grad()
    def decode(self, tokens, size=None, batch_size=256):
        """Raw tokens (B, N, D) (numpy or torch, any device) -> (B, size, size, 3) uint8 numpy images."""
        tokens = torch.as_tensor(tokens)
        device = self.token_mean.device
        out = []
        for i in range(0, len(tokens), batch_size):
            img = self(tokens[i : i + batch_size].to(device))
            if size is not None and size != img.shape[-1]:
                img = F.interpolate(img, size=(size, size), mode="bilinear", align_corners=False)
            out.append((img.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu())
        return torch.cat(out).numpy()

    def save_checkpoint(self, path, meta=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "config": self.config, "meta": meta or {}}, path)

    @classmethod
    def load_checkpoint(cls, path, device="cpu"):
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(**payload["config"]).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload.get("meta", {})


def psnr(pred, target):
    """Peak signal-to-noise ratio (dB) of [0, 1] images, per image."""
    mse = ((pred - target) ** 2).flatten(1).mean(dim=1).clamp(min=1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def resize_frames(frames_uint8, size):
    """(T, H, W, 3) uint8 numpy -> (T, 3, size, size) uint8 torch, area-averaged."""
    x = torch.from_numpy(np.ascontiguousarray(frames_uint8)).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(size, size), mode="area")
    return x.round().clamp(0, 255).byte()
