"""Where the red-team study finds its data, weights and runs, and how old run files are read.

Every path is relative to the working directory, so run commands from the repository root.
Sessions, galleries, frame masks and LFW crops live in ``data/redteam/`` and every run writes
one folder to ``results/redteam/``; each command has flags to point elsewhere. Weights and the
demo's runs are set with environment variables:

* ``FACEGUARD_REDTEAM_CHECKPOINT``: the attacked recogniser
  (default ``checkpoints/method3_best.pth``);
* ``FACEGUARD_REDTEAM_LIVENESS``: Run 3 liveness weights for torch
  (default ``checkpoints/liveness_best.pth``; ``models/liveness.onnx`` is used when it is absent);
* ``FACEGUARD_REDTEAM_FRAME_RUN``: the attack run shown as "frame" glasses in the live demo;
* ``FACEGUARD_REDTEAM_RING_RUN``: the adaptive run shown as "ring" glasses in the live demo.

Runs recorded before the move store paths such as ``data\\innovation\\frames\\owner\\...`` (written
on Windows, under the old folder names). :func:`stored_path` maps them to the current layout,
so old runs load unchanged on any operating system.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

LEGACY_DATA = "data/innovation"
LEGACY_RESULTS = "results/innovation"


def _env_path(name: str, default: str) -> Path:
    raw = os.environ.get(name, "").strip().strip('"').strip("'")
    return Path(raw) if raw else Path(default)


DATA_DIR = Path("data/redteam")
RESULTS_DIR = Path("results/redteam")


def data_dir() -> Path:
    return DATA_DIR


def results_dir() -> Path:
    return RESULTS_DIR


def recognizer_checkpoint() -> Path:
    return _env_path("FACEGUARD_REDTEAM_CHECKPOINT", "checkpoints/method3_best.pth")


def liveness_checkpoint() -> Path:
    return _env_path("FACEGUARD_REDTEAM_LIVENESS", "checkpoints/liveness_best.pth")


def models_dir() -> Path:
    return _env_path("FACEGUARD_MODELS", "models")


def live_frame_run() -> Path | None:
    """Attack run (``advglasses_impersonate``) behind the demo's "frame" glasses."""
    raw = os.environ.get("FACEGUARD_REDTEAM_FRAME_RUN", "").strip()
    return stored_path(raw) if raw else None


def live_ring_run() -> Path | None:
    """Adaptive run (``adaptive_optimize``) behind the demo's "ring" glasses."""
    raw = os.environ.get("FACEGUARD_REDTEAM_RING_RUN", "").strip()
    return stored_path(raw) if raw else None


def stored_text(value: str) -> str:
    """Rewrite one path string from an old run file to the current layout (other text unchanged)."""
    text = value.replace("\\", "/")
    for old, new in (
        (LEGACY_DATA, data_dir().as_posix()),
        (LEGACY_RESULTS, results_dir().as_posix()),
    ):
        if text == old or text.startswith(old + "/"):
            return new + text[len(old) :]
    if text.startswith(("data/", "results/", "checkpoints/", "models/")):
        return text
    return value


def stored_path(value: str | Path) -> Path:
    """A path read from an old run file, mapped to the current layout."""
    return Path(stored_text(str(value)))


def map_stored(obj: Any) -> Any:
    """:func:`stored_text` applied to every string inside a loaded JSON value."""
    if isinstance(obj, str):
        return stored_text(obj)
    if isinstance(obj, list):
        return [map_stored(v) for v in obj]
    if isinstance(obj, dict):
        return {k: map_stored(v) for k, v in obj.items()}
    return obj
