"""The liveness network (MobileNetV3-Large with a two-class head), inference only.

This is the "Run 3" model: a MobileNetV3-Large backbone, pretrained on ImageNet and fine-tuned on
CelebA-Spoof, that takes an 80 x 80 face crop and returns two logits, class 0 = live and
class 1 = spoof. Training added a second output (a Fourier-spectrum prediction, the "FT
generator") that helps the backbone learn texture cues; it is not used at test time, so it is
left out here and its weights are skipped when a checkpoint is loaded.

The module and parameter names match the original class, so the original checkpoint loads without
renaming anything.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import mobilenet_v3_large

NUM_CLASSES = 2
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_TRAINING_ONLY_PREFIX = "FTGenerator."


class LivenessNet(nn.Module):
    """Input: (N, 3, 80, 80) float32, RGB, scaled to [-1, 1]. Output: (N, 2) logits."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.2) -> None:
        super().__init__()
        backbone = mobilenet_v3_large(weights=None).features
        self.stem_to_s8 = backbone[:5]  # the first layers, down to 1/8 of the input size
        self.rest = backbone[5:]  # the remaining layers, 960 channels at 3 x 3
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(960, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )
        # The backbone expects ImageNet-normalised input; these buffers do that inside the model,
        # so callers only have to scale pixels to [-1, 1].
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = ((x + 1.0) / 2.0 - self.mean) / self.std  # [-1, 1] -> [0, 1] -> ImageNet statistics
        return self.head(self.rest(self.stem_to_s8(x)))


def load_checkpoint(path: str | Path) -> LivenessNet:
    """Build a LivenessNet in eval mode from a training checkpoint (a saved state dict)."""
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"{path} is not a state dict (got {type(state).__name__})")
    cleaned = {}
    for key, value in state.items():
        key = key.removeprefix("module.")  # saved from a DataParallel model
        if not key.startswith(_TRAINING_ONLY_PREFIX):
            cleaned[key] = value
    net = LivenessNet()
    net.load_state_dict(cleaned, strict=True)  # a wrong or partial checkpoint fails loudly
    return net.eval()
