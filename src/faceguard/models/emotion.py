"""A small residual network for facial expressions on 48 x 48 grayscale faces.

Four stages of two residual blocks each (32, 64, 128, 256 channels) with global average pooling:
about 1.2 million weights, a few milliseconds on a laptop CPU. Residual blocks (a block adds its
input back to its output) keep a network this deep easy to train from scratch on a small dataset.
"""

from __future__ import annotations

import torch
from torch import nn

from faceguard.emotion import EMOTIONS


class Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + self.shortcut(x))


class EmotionNet(nn.Module):
    """(N, 1, 48, 48) in [-1, 1] -> (N, 7) logits, in the order of ``EMOTIONS``."""

    def __init__(
        self, width: int = 32, num_classes: int = len(EMOTIONS), dropout: float = 0.3
    ) -> None:
        super().__init__()
        if width < 8:
            raise ValueError("width must be at least 8")
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True)
        )
        sizes = [width, width * 2, width * 4, width * 8]
        layers: list[nn.Module] = []
        previous = width
        for i, channels in enumerate(sizes):
            stride = 1 if i == 0 else 2
            layers += [Block(previous, channels, stride), Block(channels, channels, 1)]
            previous = channels
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(previous, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.layers(self.stem(x))))
