"""
config.py – feature flags for the innovation extension from the environment.
"""
from __future__ import annotations

import os


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def enabled() -> bool:
    """INNOVATION_ENABLED=1 mounts the innovation API."""
    return _flag("INNOVATION_ENABLED")


def research_mode() -> bool:
    """INNOVATION_RESEARCH_MODE=1 unlocks file-mode analysis and data collection."""
    return _flag("INNOVATION_RESEARCH_MODE")
