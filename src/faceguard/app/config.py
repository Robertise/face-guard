"""Settings of the app, read from ``configs/app.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from faceguard.pose import POSE_BINS

DEFAULT_CONFIG = Path("configs/app.yaml")
_KEYS = {"pipeline", "database", "models_dir", "threshold", "thresholds", "enroll"}
_ENROLL_KEYS = {"poses", "min_poses", "duplicate_margin"}


class AppConfigError(ValueError):
    """The app file is not valid."""


@dataclass(frozen=True, slots=True)
class AppConfig:
    """``threshold`` is the cosine score a face must reach to be accepted as an enrolled person.

    ``thresholds`` overrides it for one model, because the scores of different models are not on the
    same scale. The number to use comes from ``faceguard eval recognition`` (the cosine at the
    false-accept rate you want); a value changed in the app is kept in the database and wins.
    """

    pipeline: Path = Path("configs/pipeline.yaml")
    database: Path = Path("data/faceguard.db")
    models_dir: Path | None = None
    threshold: float = 0.50
    thresholds: dict[str, float] = field(default_factory=dict)
    enroll_poses: tuple[str, ...] = POSE_BINS
    enroll_min_poses: int = 1
    duplicate_margin: float = 0.0  # a new face this much above the threshold counts as a duplicate

    def threshold_for(self, model: str) -> float:
        return float(self.thresholds.get(model, self.threshold))


def load_app_config(path: str | Path | None = None) -> AppConfig:
    """Read the file; with no path, the default file, or the defaults when it is absent."""
    if path is None:
        if not DEFAULT_CONFIG.is_file():
            return AppConfig()
        path = DEFAULT_CONFIG
    path = Path(path)
    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise AppConfigError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise AppConfigError(f"{path}: the file must hold a mapping")
    extra = sorted(set(raw) - _KEYS)
    if extra:
        raise AppConfigError(f"{path}: unknown key(s) {extra}; allowed: {sorted(_KEYS)}")
    enroll = raw.get("enroll") or {}
    extra = sorted(set(enroll) - _ENROLL_KEYS)
    if extra:
        raise AppConfigError(f"{path}: enroll has unknown key(s) {extra}")
    poses = tuple(enroll.get("poses", POSE_BINS))
    unknown = [p for p in poses if p not in POSE_BINS]
    if unknown or not poses:
        raise AppConfigError(f"{path}: enroll.poses must be a non-empty subset of {POSE_BINS}")
    min_poses = int(enroll.get("min_poses", 1))
    if not 1 <= min_poses <= len(poses):
        raise AppConfigError(f"{path}: enroll.min_poses must be between 1 and {len(poses)}")
    thresholds = {str(k): float(v) for k, v in (raw.get("thresholds") or {}).items()}
    threshold = float(raw.get("threshold", 0.50))
    for value in (threshold, *thresholds.values()):
        if not -1.0 <= value <= 1.0:
            raise AppConfigError(f"{path}: thresholds are cosine scores between -1 and 1")
    models_dir = raw.get("models_dir")
    return AppConfig(
        pipeline=Path(raw.get("pipeline", "configs/pipeline.yaml")),
        database=Path(raw.get("database", "data/faceguard.db")),
        models_dir=Path(models_dir) if models_dir else None,
        threshold=threshold,
        thresholds=thresholds,
        enroll_poses=poses,
        enroll_min_poses=min_poses,
        duplicate_margin=float(enroll.get("duplicate_margin", 0.0)),
    )
