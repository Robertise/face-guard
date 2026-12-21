"""Emotion from a face crop: the seven classes, and how a crop is prepared for the model.

The model sees a 48 x 48 grayscale face, scaled to [-1, 1]. That is the format of FER2013, the
dataset it is trained on. The class order is fixed here and used by the trainer, the exported model
and the stage, so an index always means the same emotion.
"""

from __future__ import annotations

import numpy as np

EMOTIONS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
EMOJI = {
    "angry": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "happy": "😊",
    "sad": "😢",
    "surprise": "😲",
    "neutral": "😐",
}
SIZE = 48


def preprocess(face_bgr: np.ndarray) -> np.ndarray:
    """A BGR (or gray) uint8 face crop of any size -> float32 (1, 1, 48, 48) in [-1, 1]."""
    import cv2

    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("preprocess received an empty image")
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY) if face_bgr.ndim == 3 else face_bgr
    gray = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    x = gray.astype(np.float32) / 127.5 - 1.0  # same as (x / 255 - 0.5) / 0.5
    return np.ascontiguousarray(x[None, None])


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
