"""Frozen DINOv2 visual encoder and image preprocessing shared by DINO-WM and Visual MPC."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.device import get_device
from sim.config import IMG_SIZE, OVERHEAD_CROP

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_and_resize_batch(images_uint8, crop=OVERHEAD_CROP, img_size=IMG_SIZE, device="cpu"):
    """Convert (B, H, W, 3) uint8 RGB array/tensor -> normalized (B, 3, img_size, img_size) float32."""
    x = torch.as_tensor(images_uint8, dtype=torch.float32, device=device)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if crop is not None:
        y0, y1, x0, x1 = crop
        x = x[:, y0:y1, x0:x1, :]
    x = x.permute(0, 3, 1, 2) / 255.0
    if x.shape[-2:] != (img_size, img_size):
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


class DinoEncoder(nn.Module):
    """Frozen DINOv2 ViT extracting spatial patch tokens (optionally pooled to e.g. 8x8)."""

    def __init__(self, model_name="dinov2_vits14", pool_grid=None, device=None):
        super().__init__()
        self.model_name = model_name
        self.pool_grid = pool_grid
        self.device = get_device(device)

        self.backbone = torch.hub.load("facebookresearch/dinov2", model_name, verbose=False)
        self.backbone.eval().to(self.device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_size

    @torch.no_grad()
    def encode_tensor(self, x_norm, use_fp16=True):
        """Encode normalized (B, 3, 224, 224) tensor -> (B, N_tokens, D) float32."""
        use_amp = use_fp16 and self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = self.backbone.forward_features(x_norm)
            tokens = out["x_norm_patchtokens"]  # (B, G*G, D)

        tokens = tokens.float()
        if self.pool_grid is not None:
            b, n, d = tokens.shape
            g = int(round(n ** 0.5))
            feat_map = tokens.transpose(1, 2).reshape(b, d, g, g)
            pooled = F.adaptive_avg_pool2d(feat_map, (self.pool_grid, self.pool_grid))
            tokens = pooled.flatten(2).transpose(1, 2)  # (B, pool_grid^2, D)
        return tokens

    @torch.no_grad()
    def encode_images(self, images_uint8, crop=OVERHEAD_CROP, batch_size=64, use_fp16=True):
        """Encode a list/array of (N, H, W, 3) uint8 RGB images in batches -> (N, N_tokens, D)."""
        n = len(images_uint8)
        chunks = []
        for start in range(0, n, batch_size):
            batch = images_uint8[start : start + batch_size]
            x = crop_and_resize_batch(batch, crop=crop, img_size=IMG_SIZE, device=self.device)
            chunks.append(self.encode_tensor(x, use_fp16=use_fp16).cpu())
        return torch.cat(chunks, dim=0)
