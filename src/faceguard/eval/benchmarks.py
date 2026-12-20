"""The standard verification benchmarks (LFW, CFP-FP, AgeDB-30 ...) stored as ``.bin`` files.

Each file holds already-aligned 112 x 112 photos in pairs plus a same-person flag per pair. The
files are third-party downloads without a dataset card, so before any score is trusted the
pretrained P1 model must reach its published LFW accuracy through this loader (the *sanity
gate* of the Phase 3 plan); if it does not, the files or the loader are wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from faceguard.eval import verification as ver
from faceguard.recognition.embedders import Embedder, embed_images

DEFAULT_BENCHMARKS = ("lfw", "cfp_fp", "agedb_30")


@dataclass(frozen=True, slots=True)
class Benchmark:
    name: str
    images: np.ndarray  # (2 * pairs, 112, 112, 3) uint8 RGB; pair k = images 2k and 2k + 1
    same: np.ndarray  # (pairs,) bool

    @property
    def pairs(self) -> int:
        return len(self.same)


def _decode(raw: bytes) -> np.ndarray:
    import cv2

    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("a benchmark image could not be decoded")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_benchmark(path: str | Path, name: str | None = None) -> Benchmark:
    path = Path(path)
    images, same = ver.load_bin(path, _decode)
    shapes = {im.shape for im in images}
    if shapes != {(112, 112, 3)}:
        raise ValueError(f"{path}: expected 112 x 112 crops, found {sorted(shapes)}")
    return Benchmark(name or path.stem, np.stack(images), same)


def find_benchmarks(directory: str | Path, names: tuple[str, ...] = DEFAULT_BENCHMARKS):
    """The ``<name>.bin`` files that exist in ``directory`` (missing ones are skipped)."""
    directory = Path(directory)
    return [directory / f"{n}.bin" for n in names if (directory / f"{n}.bin").is_file()]


def score_benchmark(embedder: Embedder, bench: Benchmark, flip: bool = True) -> dict:
    """Accuracy (10-fold), AUC, EER and TAR at FAR for one benchmark."""
    emb = embed_images(embedder, list(bench.images), flip=flip)
    sims = np.sum(emb[0::2] * emb[1::2], axis=1)
    fold = ver.kfold_accuracy(sims, bench.same)
    pos, neg = sims[bench.same], sims[~bench.same]
    return {
        "pairs": bench.pairs,
        "accuracy": fold.accuracy,
        "accuracy_std": fold.std,
        "threshold": fold.threshold,
        "auc": ver.auc(pos, neg),
        "eer": ver.eer(pos, neg),
        "tar_at_far": {str(k): v for k, v in ver.tar_at_far(pos, neg, (1e-2, 1e-3)).items()},
    }
