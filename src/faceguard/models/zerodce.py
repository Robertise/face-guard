"""A small network that fixes exposure by drawing a light curve for every pixel (Zero-DCE++ style).

The idea (Guo et al., "Zero-Reference Deep Curve Estimation", and its faster version
"Zero-DCE++"): instead of mapping a dark image to a bright one directly, the network predicts a
*curve parameter map* ``A`` with one value per pixel and colour channel, between -1 and 1. A curve
is then applied again and again to the image ``x`` (values in [0, 1]):

    x  <-  x + A * x * (1 - x)

Where ``A`` is positive the pixel gets brighter, where it is negative darker, and the curve keeps
every value inside [0, 1] and keeps the order of brightness, so nothing is clipped and edges are
not reversed. Applying it ``iterations`` times with the same ``A`` is a cheap way to get a strong
adjustment (Zero-DCE++ does this to avoid predicting 8 separate maps).

The network that predicts ``A`` is seven small convolutions. Each uses a depth-wise 3 x 3
convolution (one filter per channel) followed by a 1 x 1 convolution, which has far fewer weights
than a normal 3 x 3 convolution: about 10 thousand weights in total. Early layers are wired to
late layers by concatenation (as in a U-Net) so fine detail survives.

This is written from the papers' descriptions; no code of the original repository is used (its
licence forbids commercial use).
"""

from __future__ import annotations

import torch
from torch import nn

INPUT_CHANNELS = 3


class SeparableConv(nn.Module):
    """Depth-wise 3 x 3 convolution, then a 1 x 1 convolution that mixes the channels."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class CurveNet(nn.Module):
    """Predicts the curve map ``A`` and applies it ``iterations`` times.

    ``forward`` takes RGB in [0, 1], shape (N, 3, H, W), and returns the enhanced image and ``A``.
    """

    def __init__(self, width: int = 32, iterations: int = 8) -> None:
        super().__init__()
        if width < 4 or iterations < 1:
            raise ValueError("width must be at least 4 and iterations at least 1")
        self.iterations = iterations
        self.c1 = SeparableConv(INPUT_CHANNELS, width)
        self.c2 = SeparableConv(width, width)
        self.c3 = SeparableConv(width, width)
        self.c4 = SeparableConv(width, width)
        self.c5 = SeparableConv(width * 2, width)  # input: c4 and c3 side by side
        self.c6 = SeparableConv(width * 2, width)  # input: c5 and c2 side by side
        self.c7 = SeparableConv(width * 2, INPUT_CHANNELS)  # input: c6 and c1 side by side
        self.act = nn.ReLU(inplace=True)

    def curve_map(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.act(self.c1(x))
        x2 = self.act(self.c2(x1))
        x3 = self.act(self.c3(x2))
        x4 = self.act(self.c4(x3))
        x5 = self.act(self.c5(torch.cat([x4, x3], dim=1)))
        x6 = self.act(self.c6(torch.cat([x5, x2], dim=1)))
        return torch.tanh(self.c7(torch.cat([x6, x1], dim=1)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.curve_map(x)
        out = x
        for _ in range(self.iterations):
            out = out + a * out * (1.0 - out)
        return out, a


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
