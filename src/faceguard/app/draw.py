"""Drawing the result on the camera picture: a box in a colour that says what happened."""

from __future__ import annotations

import numpy as np

GREEN = (46, 160, 67)  # accepted
RED = (219, 68, 55)  # refused: not live, or unknown
ORANGE = (240, 165, 0)  # waiting: checking, move, turn
GREY = (140, 140, 140)

_COLOURS = {
    "accepted": GREEN,
    "unknown": RED,
    "spoof": RED,
    "checking": ORANGE,
    "move_closer": ORANGE,
    "move_back": ORANGE,
    "turn": ORANGE,
    "too_dark": ORANGE,
    "empty_gallery": ORANGE,
    "captured": GREEN,  # enrolment: this view was just saved
    "next_view": ORANGE,  # enrolment: waiting for another head pose
}


def colour_for(status: str) -> tuple[int, int, int]:
    """RGB colour for a report status."""
    return _COLOURS.get(status, GREY)


def mirror_box(box: list[int] | tuple | None, width: int) -> list[int] | None:
    """The same box on the left-right mirrored picture of this width."""
    if box is None:
        return None
    x, y, w, h = (int(v) for v in box)
    return [width - x - w, y, w, h]


def annotate(image_rgb: np.ndarray, box: list[int] | tuple | None, status: str, text: str):
    """A copy of the RGB picture with the face box and a one-line label. No box, no change."""
    import cv2

    out = np.ascontiguousarray(image_rgb).copy()
    if box is None:
        return out
    x, y, w, h = (int(v) for v in box)
    colour = colour_for(status)
    thickness = max(2, round(min(out.shape[:2]) / 160))
    cv2.rectangle(out, (x, y), (x + w, y + h), colour, thickness)
    scale = max(0.5, min(out.shape[:2]) / 800)
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    top = y - th - baseline - 6
    if top < 0:  # no room above the box: write inside it
        top = y + 2
    cv2.rectangle(out, (x, top), (x + tw + 8, top + th + baseline + 6), colour, -1)
    cv2.putText(
        out, text, (x + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2,
        cv2.LINE_AA,
    )  # fmt: skip
    return out
