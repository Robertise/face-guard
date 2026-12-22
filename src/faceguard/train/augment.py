"""Augmentation done on the GPU, on a whole batch at once.

Photos reach the model already aligned, so the changes are mild: a mirror image, a small shift and
zoom, brightness and contrast, and, for a share of the batch, damage that a webcam produces
(low resolution, blur, loss of colour). Training on that damage is what lets a model trained on
sharp web photos cope with a laptop camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class AugmentConfig:
    flip_p: float = 0.5
    max_shift: float = 0.04  # fraction of the image width
    zoom: float = 0.08  # scale drawn from [1 - zoom, 1 + zoom]
    max_rotation_deg: float = 4.0
    brightness: float = 0.2  # added, on the [-1, 1] pixel scale
    contrast: float = 0.25  # multiplied, from [1 - c, 1 + c]
    lowres_p: float = 0.15
    lowres_range: tuple[int, int] = (28, 90)
    blur_p: float = 0.10
    gray_p: float = 0.05


def to_float(images: torch.Tensor) -> torch.Tensor:
    """uint8 (N, H, W, 3) -> float (N, 3, H, W) in [-1, 1]."""
    return images.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)


def _gaussian_kernel(sigma: float, radius: int = 2) -> torch.Tensor:
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k1 = torch.exp(-(xs**2) / (2 * sigma**2))
    k1 = k1 / k1.sum()
    return (k1[:, None] * k1[None, :]).view(1, 1, 2 * radius + 1, 2 * radius + 1)


def augment(
    images: torch.Tensor, cfg: AugmentConfig, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Augmented float batch (N, 3, H, W) in [-1, 1] from uint8 (N, H, W, 3)."""
    x = to_float(images)
    n, _, h, w = x.shape
    dev = x.device

    def uniform(low: float, high: float, *shape: int) -> torch.Tensor:
        r = torch.rand(*shape, device=dev, generator=generator)
        return low + (high - low) * r

    # mirror image
    flip = torch.rand(n, device=dev, generator=generator) < cfg.flip_p
    x = torch.where(flip.view(n, 1, 1, 1), x.flip(3), x)

    # small shift, zoom and rotation in one resampling step
    angle = uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg, n) * math.pi / 180
    scale = uniform(1 - cfg.zoom, 1 + cfg.zoom, n)
    tx = uniform(-cfg.max_shift, cfg.max_shift, n) * 2  # grid units run over [-1, 1]
    ty = uniform(-cfg.max_shift, cfg.max_shift, n) * 2
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], dim=1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # brightness and contrast
    contrast = uniform(1 - cfg.contrast, 1 + cfg.contrast, n).view(n, 1, 1, 1)
    bright = uniform(-cfg.brightness, cfg.brightness, n).view(n, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * contrast + mean + bright

    # webcam-like damage on a random part of the batch (one setting for that part)
    low = torch.rand(n, device=dev, generator=generator) < cfg.lowres_p
    if low.any():
        side = int(uniform(cfg.lowres_range[0], cfg.lowres_range[1] + 1, 1).item())
        part = x[low]
        small = F.interpolate(part, size=(side, side), mode="bilinear", antialias=True)
        x[low] = F.interpolate(small, size=(h, w), mode="bilinear")
    blur = torch.rand(n, device=dev, generator=generator) < cfg.blur_p
    if blur.any():
        sigma = float(uniform(0.6, 1.6, 1).item())
        kernel = _gaussian_kernel(sigma).to(dev)
        part = x[blur]
        c = part.shape[1]
        part = F.conv2d(
            F.pad(part, (2, 2, 2, 2), mode="replicate"), kernel.expand(c, 1, 5, 5), groups=c
        )
        x[blur] = part
    gray = torch.rand(n, device=dev, generator=generator) < cfg.gray_p
    if gray.any():
        x[gray] = x[gray].mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)

    return x.clamp_(-1.0, 1.0)
