"""Distance gate: is the face a sensible size for a liveness decision?

A face far from the camera has too few pixels for the model; a face filling the frame is usually
a phone or print held up to the lens. The gate compares the face width with the frame width.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum


class GateStatus(StrEnum):
    OK = "ok"
    TOO_FAR = "too_far"
    TOO_CLOSE = "too_close"


def face_size_status(
    box: Sequence[int | float] | None,
    frame_width: int | float,
    min_ratio: float,
    max_ratio: float,
) -> GateStatus:
    """Classify ``face width / frame width``. A missing or empty box counts as too far."""
    if box is None or len(box) < 3 or frame_width <= 0:
        return GateStatus.TOO_FAR
    face_width = float(box[2])
    if face_width <= 0:
        return GateStatus.TOO_FAR
    ratio = face_width / float(frame_width)
    if ratio < min_ratio:
        return GateStatus.TOO_FAR
    if ratio > max_ratio:
        return GateStatus.TOO_CLOSE
    return GateStatus.OK
