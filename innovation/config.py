"""
config.py – feature flags for the innovation extension from the environment.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _path_setting(name: str) -> Optional[Path]:
    raw = os.environ.get(name, "").strip().strip('"').strip("'")
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute() and not p.exists():
        cand = _REPO_ROOT / p
        if cand.exists():
            return cand
    return p


def enabled() -> bool:
    """INNOVATION_ENABLED=1 mounts the innovation API."""
    return _flag("INNOVATION_ENABLED")


def research_mode() -> bool:
    """INNOVATION_RESEARCH_MODE=1 unlocks file-mode analysis and data collection."""
    return _flag("INNOVATION_RESEARCH_MODE")


def live_frame_run() -> Optional[Path]:
    """INNOVATION_LIVE_FRAME_RUN points to the advglasses_impersonate run for the 'frame' slot."""
    return _path_setting("INNOVATION_LIVE_FRAME_RUN")


def live_ring_run() -> Optional[Path]:
    """INNOVATION_LIVE_RING_RUN points to the adaptive_optimize run for the 'ring' slot."""
    return _path_setting("INNOVATION_LIVE_RING_RUN")
