"""Is the face too dark or too bright? Measured on the aligned 112 x 112 crop.

Only the middle of the crop is measured (the face, not the corners, which hold hair and
background). The decision uses the *median* brightness, which a few specular highlights or a
bright window behind the head cannot move much.

Images in this package are RGB, uint8, shape (H, W, 3), the same as the recognizers take.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Rec. 601 luma weights, the usual way to turn RGB into one brightness number.
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


@dataclass(frozen=True, slots=True)
class LightingStats:
    median: float  # median brightness of the face area, 0..255
    p5: float
    p95: float
    low_clip: float  # share of face pixels that are almost black
    high_clip: float  # share that are almost white


@dataclass(frozen=True, slots=True)
class Thresholds:
    """When a crop counts as badly exposed. Chosen on data by ``faceguard eval lighting``."""

    dark_median: float = 60.0
    bright_median: float = 200.0
    bright_clip: float = 0.25  # this many near-white pixels also count as too bright
    # Below these the picture holds so little light that the recognizer sees noise, and noise looks
    # the same on every face: strangers start to match. They use the *bright* end of the face (95th
    # percentile: highlights, eyes, teeth), which says more about the light and less about the skin
    # than the median does.
    refuse_p95: float = 80.0  # never recognise below this
    enrol_p95: float = 100.0  # never enrol below this


def luma(image: np.ndarray) -> np.ndarray:
    """Brightness of each pixel, float32, 0..255."""
    return np.asarray(image, dtype=np.float32) @ LUMA


def face_area(image: np.ndarray) -> np.ndarray:
    """The middle of the crop: roughly forehead to chin and cheek to cheek."""
    h, w = image.shape[:2]
    return image[int(h * 0.18) : int(h * 0.92), int(w * 0.18) : int(w * 0.82)]


def measure(image: np.ndarray) -> LightingStats:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"expected an RGB uint8 image, got {image.dtype} {image.shape}")
    y = luma(face_area(image))
    p5, median, p95 = np.percentile(y, [5, 50, 95])
    return LightingStats(
        median=float(median),
        p5=float(p5),
        p95=float(p95),
        low_clip=float((y < 8).mean()),
        high_clip=float((y > 247).mean()),
    )


def too_dark(stats: LightingStats, thresholds: Thresholds = Thresholds()) -> bool:
    """Too little light to tell people apart at all."""
    return stats.p95 < thresholds.refuse_p95


def can_enrol(stats: LightingStats, thresholds: Thresholds = Thresholds()) -> bool:
    """Enough light to keep this photo as the reference others are compared with."""
    return stats.p95 >= thresholds.enrol_p95


def classify(stats: LightingStats, thresholds: Thresholds = Thresholds()) -> str:
    """``dark``, ``bright`` or ``normal``."""
    if stats.median < thresholds.dark_median:
        return "dark"
    if stats.median > thresholds.bright_median or stats.high_clip > thresholds.bright_clip:
        return "bright"
    return "normal"
