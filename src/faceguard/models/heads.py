"""Margin-based classification heads used to train face embeddings.

A face model is trained as a classifier over the identities of the training set, then thrown
away at test time: only the embedding in front of the classifier is kept. A plain softmax
classifier separates identities but leaves them close together. A *margin* head makes the task
harder on purpose: the correct identity must win by an angle ``m``, which pushes each identity's
embeddings into a tighter cone and the cones apart.

* **ArcFace** (Deng et al., 2019): the angle to the true class is increased by a fixed margin m.
* **AdaFace** (Kim et al., 2022): the margin depends on the embedding's length, which behaves like
  an image-quality score. A sharp face (long embedding) gets a bigger margin, a blurry one a
  smaller margin, so bad images do not drag the training in the wrong direction.

Both heads work on cosine similarities between the L2-normalised embedding and the L2-normalised
class weights, multiply the result by a scale ``s``, and are followed by an ordinary cross-entropy
loss. They always compute in float32, even when the backbone runs in reduced precision.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

_EPS = 1e-3


class _MarginHead(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int, scale: float) -> None:
        super().__init__()
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.normal_(self.weight, std=0.01)

    def cosine(self, embedding: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embedding.float(), dim=1)
        w = F.normalize(self.weight.float(), dim=1)
        return (emb @ w.t()).clamp(-1 + _EPS, 1 - _EPS)


class ArcFaceHead(_MarginHead):
    """Logits ``s * cos(theta + m)`` for the true class and ``s * cos(theta)`` for the rest."""

    def __init__(
        self, embed_dim: int, num_classes: int, scale: float = 64.0, margin: float = 0.5
    ) -> None:
        super().__init__(embed_dim, num_classes, scale)
        self.margin = margin
        # theta + m must stay below pi, otherwise cos() turns back up and the loss rewards the
        # wrong thing. Beyond that point the standard fix is a straight-line penalty.
        self._threshold = math.cos(math.pi - margin)
        self._fallback = math.sin(math.pi - margin) * margin

    def forward(self, embedding: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cos = self.cosine(embedding)
        sin = torch.sqrt(1.0 - cos * cos)
        with_margin = cos * math.cos(self.margin) - sin * math.sin(self.margin)
        with_margin = torch.where(cos > self._threshold, with_margin, cos - self._fallback)
        one_hot = F.one_hot(labels, cos.shape[1]).bool()
        return self.scale * torch.where(one_hot, with_margin, cos)


class AdaFaceHead(_MarginHead):
    """ArcFace-style angular margin plus an additive margin, both scaled by image quality.

    Quality is the embedding length, standardised with a running mean and standard deviation over
    recent batches (``momentum`` is how fast they follow), then multiplied by ``h`` and clipped to
    [-1, 1]. For the true class: ``cos(theta - m * q) - m - m * q`` (q = that quality term).
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        scale: float = 64.0,
        margin: float = 0.4,
        h: float = 0.333,
        momentum: float = 0.01,
    ) -> None:
        super().__init__(embed_dim, num_classes, scale)
        self.margin = margin
        self.h = h
        self.momentum = momentum
        self.register_buffer("batch_mean", torch.tensor(20.0))
        self.register_buffer("batch_std", torch.tensor(100.0))

    def quality(self, embedding: torch.Tensor) -> torch.Tensor:
        """Standardised embedding length per sample, in [-1, 1]; updates the running statistics."""
        norms = torch.linalg.norm(embedding.detach().float(), dim=1).clamp(0.001, 100.0)
        if self.training:
            with torch.no_grad():
                self.batch_mean.mul_(1 - self.momentum).add_(norms.mean() * self.momentum)
                self.batch_std.mul_(1 - self.momentum).add_(norms.std() * self.momentum)
        z = (norms - self.batch_mean) / (self.batch_std + _EPS)
        return (z * self.h).clamp(-1.0, 1.0)

    def forward(self, embedding: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        q = self.quality(embedding)
        cos = self.cosine(embedding)
        one_hot = F.one_hot(labels, cos.shape[1]).bool()
        theta = torch.acos(cos)
        angular = torch.where(one_hot, (-self.margin * q).unsqueeze(1), torch.zeros_like(cos))
        theta_m = (theta + angular).clamp(_EPS, math.pi - _EPS)
        out = torch.cos(theta_m)
        additive = torch.where(
            one_hot, (self.margin + self.margin * q).unsqueeze(1), torch.zeros_like(cos)
        )
        return self.scale * (out - additive)


def build_head(name: str, embed_dim: int, num_classes: int, **kwargs: float) -> _MarginHead:
    heads = {"arcface": ArcFaceHead, "adaface": AdaFaceHead}
    try:
        return heads[name](embed_dim, num_classes, **kwargs)
    except KeyError:
        raise ValueError(f"unknown head {name!r}; choose one of {sorted(heads)}") from None
