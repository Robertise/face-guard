"""Finding training identities that also appear in the test benchmarks.

CASIA-WebFace, like most web-scraped face sets, contains some of the same celebrities as LFW,
CFP-FP and AgeDB-30. A model trained on those people and then tested on them scores higher than it
would on strangers, so the headline numbers would be flattering. The audit looks for such people
by their faces rather than their names (the training folders are numbers and the benchmark files
carry no names):

1. embed a few photos of every training identity with a strong pretrained model and average them
   into one *centroid* per identity;
2. embed every benchmark photo;
3. an identity is *suspect* when at least ``min_hits`` benchmark photos are more similar to its
   centroid than ``threshold``.

Suspect identities are removed from training. The threshold is deliberately on the cautious side:
dropping a few innocent identities costs nothing, keeping a leaked one invalidates a number.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from faceguard.recognition.embedders import Embedder, embed_images, l2_normalize


@dataclass(frozen=True, slots=True)
class Suspect:
    identity: str
    hits: int  # benchmark photos above the threshold
    best_score: float
    best_source: str  # benchmark name of the most similar photo


def class_centroids(
    embedder: Embedder,
    folders: dict[str, list[Path]],
    per_class: int = 5,
    batch_size: int = 128,
    progress=None,
) -> tuple[list[str], np.ndarray]:
    """One unit-length centroid per identity, from up to ``per_class`` evenly spread photos."""
    import cv2

    names: list[str] = []
    vectors: list[np.ndarray] = []
    for n, (name, files) in enumerate(sorted(folders.items())):
        step = max(1, len(files) // per_class)
        chosen = files[::step][:per_class]
        images = []
        for path in chosen:
            image = cv2.imread(str(path))
            if image is not None:
                images.append(cv2.cvtColor(cv2.resize(image, (112, 112)), cv2.COLOR_BGR2RGB))
        if not images:
            continue
        emb = embed_images(embedder, images, batch_size=batch_size, flip=False)
        names.append(name)
        vectors.append(l2_normalize(emb.mean(axis=0, keepdims=True))[0])
        if progress and (n + 1) % 500 == 0:
            progress(f"centroids: {n + 1}/{len(folders)} identities")
    return names, np.stack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)


def find_suspects(
    names: list[str],
    centroids: np.ndarray,
    probes: dict[str, np.ndarray],
    threshold: float = 0.45,
    min_hits: int = 2,
    block: int = 4096,
) -> list[Suspect]:
    """Identities whose centroid is close to at least ``min_hits`` photos of some benchmark.

    ``probes`` maps a benchmark name to its (N, D) unit embeddings.
    """
    if len(names) != len(centroids):
        raise ValueError("one name per centroid is required")
    hits = np.zeros(len(names), dtype=np.int64)
    best = np.full(len(names), -1.0, dtype=np.float32)
    source = [""] * len(names)
    for bench, emb in probes.items():
        for start in range(0, len(emb), block):
            sims = centroids @ emb[start : start + block].T  # (identities, probes)
            hits += (sims >= threshold).sum(axis=1)
            top = sims.max(axis=1)
            improved = top > best
            best = np.where(improved, top, best)
            for i in np.nonzero(improved)[0]:
                source[i] = bench
    return [
        Suspect(names[i], int(hits[i]), float(best[i]), source[i])
        for i in np.nonzero(hits >= min_hits)[0]
    ]
