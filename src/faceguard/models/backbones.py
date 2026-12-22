"""Face embedding networks: a light MobileFaceNet-style CNN (R1) and IResNet-50 / IR-101 (R2).

Every backbone takes an aligned face crop, shape (N, 3, 112, 112), RGB scaled to [-1, 1], and
returns an embedding of shape (N, 512). The embedding is *not* normalised here: the training loss
needs its length (AdaFace reads it as an image-quality signal), and the exported ONNX model adds
the normalisation step itself.

The IResNet layout follows the ArcFace papers' "IR" networks (a ResNet whose blocks put batch
norm before the first convolution and use PReLU); MobileFaceNet follows Chen et al., 2018 (inverted
residual blocks and a global depthwise convolution instead of average pooling). Both are written
out here so that every layer is ours.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

INPUT_SIZE = 112
EMBED_DIM = 512


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ── IResNet ───────────────────────────────────────────────────────────────────────────────


class IBasicBlock(nn.Module):
    """BN, 3x3 conv, BN, PReLU, 3x3 conv (stride), BN, plus a shortcut."""

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels, eps=1e-5)
        self.conv1 = nn.Conv2d(in_channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels, eps=1e-5)
        self.prelu = nn.PReLU(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels, eps=1e-5)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels, eps=1e-5),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.bn3(self.conv2(self.prelu(self.bn2(self.conv1(self.bn1(x))))))
        return out + identity


class IResNet(nn.Module):
    def __init__(
        self, layers: tuple[int, int, int, int], embed_dim: int = EMBED_DIM, dropout: float = 0.0
    ) -> None:
        super().__init__()
        widths = (64, 128, 256, 512)
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64, eps=1e-5)
        self.prelu = nn.PReLU(64)
        stages = []
        in_channels = 64
        for width, blocks in zip(widths, layers, strict=True):
            stage = [IBasicBlock(in_channels, width, stride=2)]
            stage += [IBasicBlock(width, width) for _ in range(blocks - 1)]
            stages.append(nn.Sequential(*stage))
            in_channels = width
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        self.bn2 = nn.BatchNorm2d(512, eps=1e-5)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(512 * 7 * 7, embed_dim)
        self.features = nn.BatchNorm1d(embed_dim, eps=1e-5)
        nn.init.constant_(self.features.weight, 1.0)
        self.features.weight.requires_grad_(False)  # fixed scale, as in the ArcFace recipe
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, 0, 0.1)
            elif isinstance(module, IBasicBlock):
                # Each block starts as the identity, so a 100-layer network trains from step one.
                nn.init.zeros_(module.bn3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prelu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.dropout(torch.flatten(self.bn2(x), 1))
        return self.features(self.fc(x))


# ── MobileFaceNet ─────────────────────────────────────────────────────────────────────────


def _conv_bn_prelu(
    in_ch: int, out_ch: int, kernel: int, stride: int, padding: int, groups: int = 1
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride, padding, groups=groups, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.PReLU(out_ch),
    )


class InvertedResidual(nn.Module):
    """1x1 expand, 3x3 depthwise, 1x1 project; a shortcut when the shape does not change."""

    def __init__(self, in_ch: int, out_ch: int, stride: int, expansion: int) -> None:
        super().__init__()
        hidden = in_ch * expansion
        self.body = nn.Sequential(
            _conv_bn_prelu(in_ch, hidden, 1, 1, 0),
            _conv_bn_prelu(hidden, hidden, 3, stride, 1, groups=hidden),
            nn.Conv2d(hidden, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = stride == 1 and in_ch == out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.body(x)
        return x + out if self.shortcut else out


# (expansion, output channels, repeats, first stride) as in the MobileFaceNet paper.
_MOBILEFACENET_SETTINGS = (
    (2, 64, 5, 2),
    (4, 128, 1, 2),
    (2, 128, 6, 1),
    (4, 128, 1, 2),
    (2, 128, 2, 1),
)


class MobileFaceNet(nn.Module):
    def __init__(self, embed_dim: int = EMBED_DIM) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            _conv_bn_prelu(3, 64, 3, 2, 1),  # 112 -> 56
            _conv_bn_prelu(64, 64, 3, 1, 1, groups=64),
        ]
        in_ch = 64
        for expansion, out_ch, repeats, stride in _MOBILEFACENET_SETTINGS:
            for i in range(repeats):
                layers.append(InvertedResidual(in_ch, out_ch, stride if i == 0 else 1, expansion))
                in_ch = out_ch
        layers.append(_conv_bn_prelu(in_ch, 512, 1, 1, 0))  # 7 x 7 x 512
        self.features = nn.Sequential(*layers)
        # Global depthwise convolution: a learned weighting of the 7 x 7 positions per channel.
        self.gdc = nn.Sequential(
            nn.Conv2d(512, 512, 7, 1, 0, groups=512, bias=False), nn.BatchNorm2d(512)
        )
        self.linear = nn.Conv2d(512, embed_dim, 1, 1, 0, bias=False)
        self.out_bn = nn.BatchNorm1d(embed_dim)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gdc(self.features(x))
        return self.out_bn(torch.flatten(self.linear(x), 1))


# ── registry ──────────────────────────────────────────────────────────────────────────────

BACKBONES: dict[str, Callable[..., nn.Module]] = {
    "mobilefacenet": MobileFaceNet,
    "ir50": lambda **kw: IResNet((3, 4, 14, 3), **kw),
    "ir101": lambda **kw: IResNet((3, 13, 30, 3), **kw),
}


def build_backbone(name: str, **kwargs: float) -> nn.Module:
    try:
        factory = BACKBONES[name]
    except KeyError:
        raise ValueError(f"unknown backbone {name!r}; choose one of {sorted(BACKBONES)}") from None
    return factory(**kwargs)
