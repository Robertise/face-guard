"""Which face crop should the models look at?

The front-end makes the aligned 112 x 112 crop. When the lighting stage has fixed a badly exposed
face it adds a corrected crop; recognition and emotion then read that one. Liveness never does: it
looks at the original frame, because a "fixed" picture could hide the clues of a photo or screen.
"""

from __future__ import annotations

import numpy as np

from faceguard.core.types import Context


def face_crop(ctx: Context) -> np.ndarray | None:
    """The BGR crop for recognition and emotion, or None when there is no aligned face."""
    lighting = ctx.results.get("lighting")
    image = getattr(lighting, "image", None)
    if image is not None:
        return image
    front = ctx.results.get("frontend")
    return getattr(front, "aligned", None)
