"""Classical ways to fix a badly exposed face crop. They are the baselines the learned model
(Zero-DCE++) has to beat, and the fallback when no model file is installed.

All functions take and return RGB uint8 images of the same shape.
"""

from __future__ import annotations

import numpy as np

from faceguard.lighting.stats import face_area, luma

MAX_GAIN = 8.0  # a pixel is never made more than 8 times brighter: beyond that it is mostly noise


def auto_gamma(image: np.ndarray, target: float = 0.45) -> np.ndarray:
    """Move the median brightness of the face to ``target`` (0..1) with a power curve.

    The curve is applied to brightness only and every colour channel is scaled by the same factor,
    so the colour balance (and the skin tone) stays as it was.
    """
    y = luma(image)
    median = float(np.median(luma(face_area(image)))) / 255.0
    median = min(max(median, 1.0 / 255.0), 254.0 / 255.0)
    gamma = float(np.log(target) / np.log(median))
    gamma = min(max(gamma, 0.25), 4.0)
    curved = 255.0 * (y / 255.0) ** gamma
    gain = np.minimum(curved / np.maximum(y, 1.0), MAX_GAIN)
    return np.clip(image.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


def clahe(image: np.ndarray, clip_limit: float = 2.0, grid: int = 4) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation on the lightness channel (LAB)."""
    import cv2

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    equaliser = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    lab[:, :, 0] = equaliser.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gamma_then_clahe(image: np.ndarray) -> np.ndarray:
    """First put the brightness in range, then even out the local contrast."""
    return clahe(auto_gamma(image))


METHODS = {
    "gamma": auto_gamma,
    "clahe": clahe,
    "gamma_clahe": gamma_then_clahe,
}
