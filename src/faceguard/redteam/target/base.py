"""What the red-team code needs from a face-recognition system under attack.

A *target* turns a camera frame into an embedding and says from which cosine score it accepts a
person. The transfer check replays the same frames through several targets, so "the old recognizer
is fooled, the new one is not" compares two targets on identical pixels.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Target(Protocol):
    """One system under attack."""

    name: str
    threshold: float  # cosine score from which a face is accepted as an enrolled person

    def embed(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Unit-length embedding of the main face, or None when the system finds no usable face."""
        ...
