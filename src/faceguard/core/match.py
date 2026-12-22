"""Comparing a face embedding with enrolled ones.

Embeddings are unit vectors, so the dot product of two of them is the cosine of the angle between
them: 1 for the same direction, 0 for unrelated, -1 for opposite. A face is accepted as an enrolled
person when its best cosine passes a threshold. Which threshold is the choice of the operating
point (how many strangers may get through); `faceguard eval recognition` measures it per model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Match:
    """The closest enrolled face. ``label`` is None when nobody passes the threshold."""

    label: str | None
    score: float  # cosine similarity of the closest enrolled face (-1 when the gallery is empty)
    index: int | None  # row of that face in the gallery
    accepted: bool


def cosine_scores(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Cosine similarity of one embedding with every row of ``gallery``; any vector length."""
    query = np.asarray(query, dtype=np.float32).reshape(-1)
    gallery = np.asarray(gallery, dtype=np.float32)
    if gallery.size == 0:
        return np.zeros(0, dtype=np.float32)
    if gallery.ndim != 2 or gallery.shape[1] != query.shape[0]:
        raise ValueError(
            f"gallery must be (N, {query.shape[0]}), got {gallery.shape}; "
            "were the faces enrolled with a different model?"
        )
    q = query / max(float(np.linalg.norm(query)), 1e-12)
    g = gallery / np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-12)
    return g @ q


def best_match(
    query: np.ndarray, gallery: np.ndarray, labels: Sequence[str], threshold: float
) -> Match:
    """The enrolled face most similar to ``query``, accepted only if its score >= ``threshold``.

    Several rows may share a label (several photos of one person); the best row decides.
    """
    if len(labels) != len(gallery):
        raise ValueError(f"{len(gallery)} gallery rows but {len(labels)} labels")
    scores = cosine_scores(query, gallery)
    if scores.size == 0:
        return Match(None, -1.0, None, False)
    index = int(np.argmax(scores))
    score = float(scores[index])
    accepted = score >= threshold
    return Match(labels[index] if accepted else None, score, index, accepted)
