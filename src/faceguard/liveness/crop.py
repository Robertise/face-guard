"""Cut the liveness input out of a frame, exactly as the model was trained to see it.

The liveness model looks at a region slightly different from the detector's face box: a bit
narrower, taller, and shifted up so it includes more forehead and hair. The four numbers in
:class:`CropSettings` describe that region relative to the box. They were calibrated for the
BlazeFace short-range box, which is what the front-end stage produces, so they must not be
changed without retraining.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

INPUT_SIZE = 80  # the model takes 80 x 80 pixels


@dataclass(frozen=True, slots=True)
class CropSettings:
    """Crop region as fractions of the detector box (defaults: the Run 3 calibration)."""

    scale_w: float = 0.88  # crop width  = box width  * scale_w
    scale_h: float = 1.33  # crop height = box height * scale_h
    shift_x: float = -0.03  # move the centre sideways by shift_x * box width
    shift_y: float = -0.13  # move the centre by shift_y * box height (negative = up)

    def __post_init__(self) -> None:
        if self.scale_w <= 0 or self.scale_h <= 0:
            raise ValueError("scale_w and scale_h must be positive")


def crop_face(
    image: np.ndarray, box: Sequence[int | float], settings: CropSettings = CropSettings()
) -> np.ndarray | None:
    """Crop the calibrated region out of a BGR frame.

    ``box`` is ``[x, y, width, height]`` in pixels. The region is clipped to the frame (no
    padding is added). Returns None when the box is empty or lies outside the frame.
    """
    if image is None or image.size == 0 or box is None:
        return None
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return None

    cx = x + w / 2.0 + settings.shift_x * w
    cy = y + h / 2.0 + settings.shift_y * h
    half_w = w * settings.scale_w / 2.0
    half_h = h * settings.scale_h / 2.0

    height, width = image.shape[:2]
    x1 = max(0, int(round(cx - half_w)))
    y1 = max(0, int(round(cy - half_h)))
    x2 = min(width, int(round(cx + half_w)))
    y2 = min(height, int(round(cy + half_h)))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def preprocess(face_bgr: np.ndarray) -> np.ndarray:
    """Turn a BGR face crop into the model input: shape (1, 3, 80, 80), float32, RGB, [-1, 1].

    Steps: shrink to 80 x 80 with area averaging, reorder BGR to RGB, scale 0..255 to -1..1.
    """
    import cv2  # imported here so the rest of this package works without OpenCV

    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("empty face image")
    if face_bgr.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
        face_bgr = cv2.resize(face_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    rgb = face_bgr[:, :, ::-1].astype(np.float32)
    scaled = (rgb / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(scaled.transpose(2, 0, 1))[None]
