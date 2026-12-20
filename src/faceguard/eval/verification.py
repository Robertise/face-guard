"""Face-verification scoring: do two photos show the same person?

A verification benchmark is a list of image pairs, each marked same-person or different-person.
A model turns every image into an embedding; the similarity of a pair is the cosine of the two
embeddings; a threshold turns it into a yes/no. This module holds the numbers computed from that:

* **k-fold accuracy** (the number papers quote for LFW, CFP-FP and AgeDB-30): pick the best
  threshold on nine folds, measure accuracy on the tenth, repeat, average;
* **TAR at FAR**: of the same-person pairs, how many are accepted when the threshold is set so
  that only a given fraction of different-person pairs gets accepted. FAR 1e-3 means one stranger
  in a thousand gets through, which is closer to what a door lock needs than plain accuracy;
* **AUC** and **EER** (the error rate at the threshold where false accepts equal false rejects).

Everything here is NumPy; no network or image library is needed. Reading the benchmark files
(`load_bin`) uses a restricted unpickler because the files come from third parties.
"""

from __future__ import annotations

import io
import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Cosine similarity lies in [-1, 1]; thresholds are searched on this grid.
_GRID = np.linspace(-1.0, 1.0, 2001)
HIST_BINS = 20_001  # resolution 1e-4 over [-1, 1] for all-pairs histograms


@dataclass(frozen=True, slots=True)
class FoldResult:
    accuracy: float  # mean over folds
    std: float
    threshold: float  # mean of the per-fold best thresholds


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def pair_similarities(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Cosine similarity of each row of ``emb_a`` with the same row of ``emb_b``."""
    return np.sum(l2_normalize(emb_a) * l2_normalize(emb_b), axis=1)


def _best_threshold(sims: np.ndarray, same: np.ndarray) -> float:
    # accuracy for every grid threshold at once: (pairs x thresholds) comparison
    predicted = sims[:, None] >= _GRID[None, :]
    accuracy = (predicted == same[:, None]).mean(axis=0)
    # Many thresholds can tie for best (anywhere in a gap between the classes): take the middle
    # of them, which is the safest choice for pairs not seen here.
    best = np.nonzero(accuracy == accuracy.max())[0]
    return float(_GRID[int(best[len(best) // 2])])


def kfold_accuracy(sims: np.ndarray, same: np.ndarray, n_folds: int = 10) -> FoldResult:
    """Ten-fold accuracy with the threshold chosen on the other nine folds.

    Folds are consecutive blocks of the pair list, as in the standard benchmark protocol (the
    files are ordered so that every block has the same mix of same/different pairs).
    """
    sims = np.asarray(sims, dtype=np.float64)
    same = np.asarray(same, dtype=bool)
    if sims.shape != same.shape or sims.ndim != 1:
        raise ValueError("sims and same must be one-dimensional and of equal length")
    if len(sims) < n_folds:
        raise ValueError(f"need at least {n_folds} pairs, got {len(sims)}")
    folds = np.array_split(np.arange(len(sims)), n_folds)
    accuracies, thresholds = [], []
    for i, test in enumerate(folds):
        train = np.concatenate([f for j, f in enumerate(folds) if j != i])
        threshold = _best_threshold(sims[train], same[train])
        accuracies.append(float(((sims[test] >= threshold) == same[test]).mean()))
        thresholds.append(threshold)
    return FoldResult(
        float(np.mean(accuracies)), float(np.std(accuracies)), float(np.mean(thresholds))
    )


def tar_at_far(
    pos: np.ndarray, neg: np.ndarray, fars: Sequence[float] = (1e-2, 1e-3, 1e-4)
) -> dict[float, float | None]:
    """True accept rate at each false accept rate, from similarities of same / different pairs.

    A FAR below 1 / (number of different pairs) cannot be measured, so it is reported as None
    instead of a number that would hide that.
    """
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.sort(np.asarray(neg, dtype=np.float64))
    result: dict[float, float | None] = {}
    for far in fars:
        if far * len(neg) < 1.0:
            result[far] = None
            continue
        # accept when sim > threshold; at most far * N strangers may exceed it
        allowed = int(np.floor(far * len(neg)))
        threshold = neg[len(neg) - allowed - 1] if allowed < len(neg) else -np.inf
        result[far] = float(np.mean(pos > threshold))
    return result


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a same-person pair scores above a different-person pair (ties = half)."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.sort(np.asarray(neg, dtype=np.float64))
    below = np.searchsorted(neg, pos, side="left")
    equal = np.searchsorted(neg, pos, side="right") - below
    return float((below + 0.5 * equal).sum() / (len(pos) * len(neg)))


def eer(pos: np.ndarray, neg: np.ndarray) -> float:
    """Error rate where the false accept rate equals the false reject rate."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    far = (neg[None, :] >= _GRID[:, None]).mean(axis=1)
    frr = (pos[None, :] < _GRID[:, None]).mean(axis=1)
    index = int(np.argmin(np.abs(far - frr)))
    return float((far[index] + frr[index]) / 2)


# ── all pairs of one image set (needs an identity label per image) ───────────────────────


def all_pairs_histograms(
    emb: np.ndarray, labels: Sequence[int], block: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of similarities of every same-identity and every different-identity pair.

    With n images there are n(n-1)/2 pairs, far too many to keep, so they are counted in bins of
    width 1e-4 as they are computed. Each pair is counted once and an image is never paired with
    itself.
    """
    emb = l2_normalize(emb)
    labels = np.asarray(labels)
    n = len(emb)
    pos_hist = np.zeros(HIST_BINS, dtype=np.int64)
    neg_hist = np.zeros(HIST_BINS, dtype=np.int64)
    for start in range(0, n, block):
        stop = min(start + block, n)
        sims = emb[start:stop] @ emb[start:].T  # rows start..stop against columns start..n
        same = labels[start:stop, None] == labels[None, start:]
        rows = np.arange(stop - start)[:, None]
        cols = np.arange(n - start)[None, :]
        keep = cols > rows  # strictly above the diagonal of the whole matrix
        index = np.clip(
            np.rint((sims + 1.0) / 2.0 * (HIST_BINS - 1)).astype(np.int64), 0, HIST_BINS - 1
        )
        pos_hist += np.bincount(index[keep & same], minlength=HIST_BINS)
        neg_hist += np.bincount(index[keep & ~same], minlength=HIST_BINS)
    return pos_hist, neg_hist


def tar_at_far_from_histograms(
    pos_hist: np.ndarray, neg_hist: np.ndarray, fars: Sequence[float] = (1e-3, 1e-4)
) -> dict[float, float | None]:
    """TAR at FAR from the histograms of :func:`all_pairs_histograms` (accepts sim >= bin)."""
    n_neg = int(neg_hist.sum())
    n_pos = int(pos_hist.sum())
    neg_above = np.cumsum(neg_hist[::-1])[::-1]  # pairs with similarity in this bin or higher
    pos_above = np.cumsum(pos_hist[::-1])[::-1]
    result: dict[float, float | None] = {}
    for far in fars:
        if n_neg == 0 or n_pos == 0 or far * n_neg < 1.0:
            result[far] = None
            continue
        ok = np.nonzero(neg_above <= far * n_neg)[0]
        first = int(ok[0])
        result[far] = float(pos_above[first] / n_pos)
    return result


def thresholds_at_far_from_histograms(
    neg_hist: np.ndarray, fars: Sequence[float] = (1e-3, 1e-4)
) -> dict[float, float | None]:
    """Cosine threshold that lets at most ``far`` of different-person pairs through (None if the
    FAR is finer than the number of pairs allows). Accept a pair when its similarity is >= this."""
    n_neg = int(neg_hist.sum())
    neg_above = np.cumsum(neg_hist[::-1])[::-1]
    result: dict[float, float | None] = {}
    for far in fars:
        if n_neg == 0 or far * n_neg < 1.0:
            result[far] = None
            continue
        first = int(np.nonzero(neg_above <= far * n_neg)[0][0])
        result[far] = float(-1.0 + 2.0 * first / (HIST_BINS - 1))
    return result


# ── benchmark files ──────────────────────────────────────────────────────────────────────


class _SafeUnpickler(pickle.Unpickler):
    """Allows only what a benchmark file legitimately contains: bytes, bools and NumPy arrays."""

    _ALLOWED = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("_codecs", "encode"),  # how Python 2 pickled byte strings
    }

    def find_class(self, module: str, name: str):  # noqa: ANN201
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a benchmark file")


def load_bin(
    path: str | Path, decode: Callable[[bytes], np.ndarray]
) -> tuple[list[np.ndarray], np.ndarray]:
    """Read an InsightFace-style benchmark ``.bin`` file: (encoded images, same-person flags).

    ``decode`` turns one encoded image (JPEG or PNG bytes) into an RGB uint8 array. Pair ``k`` is
    images ``2k`` and ``2k + 1``.
    """
    with Path(path).open("rb") as handle:
        data = _SafeUnpickler(io.BytesIO(handle.read()), encoding="bytes").load()
    try:
        bins, issame = data
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: not a benchmark file (expected a pair of lists)") from exc
    issame = np.asarray(issame, dtype=bool)
    if len(bins) != 2 * len(issame):
        raise ValueError(f"{path}: {len(bins)} images for {len(issame)} pairs (need 2 per pair)")
    images = []
    for item in bins:
        raw = item.tobytes() if isinstance(item, np.ndarray) else bytes(item)
        images.append(decode(raw))
    return images, issame
