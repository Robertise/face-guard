"""Turn per-frame liveness scores into a stable Real / Fake state.

One frame's score is noisy: a blink, a reflection or motion blur can flip it. The smoother keeps
the scores of the last ``window_s`` seconds and decides from their mean. Two thresholds with a gap
between them (hysteresis) stop the state from flickering when the mean hovers near one value:

* ``Checking``  the window holds fewer than ``min_frames`` scores, no decision yet;
* ``Real``      mean >= ``t_on``; it only drops to ``Fake`` when the mean falls below ``t_off``;
* ``Fake``      it only returns to ``Real`` when the mean reaches ``t_on`` again.

The state resets to ``Checking`` when the face disappears for more than ``reset_s`` seconds, or
when the face centre jumps by more than ``jump_ratio`` of the previous face width (probably a
different person or a different object). Pure Python, no dependencies.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from enum import StrEnum


def _centre_distance(a: Sequence[int | float], b: Sequence[int | float]) -> float:
    """Distance in pixels between the centres of two [x, y, w, h] boxes."""
    return math.hypot(
        (a[0] + a[2] / 2.0) - (b[0] + b[2] / 2.0), (a[1] + a[3] / 2.0) - (b[1] + b[3] / 2.0)
    )


class State(StrEnum):
    CHECKING = "Checking"
    REAL = "Real"
    FAKE = "Fake"


class LivenessSmoother:
    def __init__(
        self,
        window_s: float = 1.0,
        t_on: float = 0.30,
        t_off: float = 0.10,
        min_frames: int = 3,
        reset_s: float = 1.0,
        jump_ratio: float = 0.5,
    ) -> None:
        if t_off > t_on:
            raise ValueError(f"t_off ({t_off}) must be <= t_on ({t_on})")
        if window_s <= 0 or reset_s <= 0 or min_frames < 1:
            raise ValueError("window_s and reset_s must be positive and min_frames at least 1")
        self.window_s = float(window_s)
        self.t_on = float(t_on)
        self.t_off = float(t_off)
        self.min_frames = int(min_frames)
        self.reset_s = float(reset_s)
        self.jump_ratio = float(jump_ratio)

        self.history: deque[tuple[float, float]] = deque()
        self.state = State.CHECKING
        self.last_face_t: float | None = None
        self.last_box: list[int] | None = None

    def reset(self) -> None:
        """Forget everything and go back to Checking."""
        self.history.clear()
        self.state = State.CHECKING
        self.last_face_t = None
        self.last_box = None

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def _mean(self) -> float | None:
        if not self.history:
            return None
        return sum(p for _, p in self.history) / len(self.history)

    def update(
        self, t: float, p_live: float | None, box: Sequence[int | float] | None = None
    ) -> tuple[State, float | None]:
        """Feed one frame. ``t`` is seconds (increasing); ``p_live`` is None when no face was seen.

        Returns the state and the mean score over the window (None if the window is empty).
        """
        if p_live is None:
            if self.last_face_t is not None and (t - self.last_face_t) > self.reset_s:
                self.reset()
            else:
                self._prune(t)
                if len(self.history) < self.min_frames:
                    self.state = State.CHECKING
            return self.state, self._mean()

        if self.last_face_t is not None and (t - self.last_face_t) > self.reset_s:
            self.reset()

        jumped = (
            box is not None
            and len(box) >= 4
            and self.last_box is not None
            and _centre_distance(box, self.last_box) > self.jump_ratio * float(self.last_box[2])
        )
        if jumped:
            self.reset()

        self.last_face_t = t
        if box is not None and len(box) >= 4:
            self.last_box = [int(v) for v in box[:4]]

        self.history.append((t, float(p_live)))
        self._prune(t)
        mean = self._mean()
        assert mean is not None  # the score just added is inside the window

        if len(self.history) < self.min_frames:
            self.state = State.CHECKING
            return self.state, mean

        if self.state is State.CHECKING:
            self.state = State.REAL if mean >= self.t_on else State.FAKE
        elif self.state is State.REAL:
            if mean < self.t_off:
                self.state = State.FAKE
        elif mean >= self.t_on:  # State.FAKE
            self.state = State.REAL
        return self.state, mean
