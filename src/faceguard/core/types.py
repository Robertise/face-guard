"""Plain data that travels through the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class Frame:
    """One camera frame: BGR, uint8, shape (height, width, 3)."""

    image: np.ndarray
    timestamp: float = 0.0


@dataclass(frozen=True, slots=True)
class Stop:
    """Why a stage ended the run early (for example liveness saw a spoof)."""

    stage: str
    reason: str


@dataclass(slots=True)
class Context:
    """Everything known about one frame so far.

    The pipeline owns it. Stages only read it; their output is stored under their own name.
    """

    frame: Frame
    results: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    stop: Stop | None = None

    @property
    def total_ms(self) -> float:
        return sum(self.timings_ms.values())
