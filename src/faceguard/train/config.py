"""Training settings from a YAML file, with command-line overrides."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml

from faceguard.train.augment import AugmentConfig
from faceguard.train.loop import TrainConfig


class TrainConfigError(ValueError):
    """The training file has an unknown or badly typed setting."""


def load_train_config(path: str | Path, **overrides: Any) -> TrainConfig:
    """Read ``path`` (a YAML mapping) into a TrainConfig. Unknown keys are errors, not ignored,
    so a typo such as ``epoch: 5`` cannot silently train with the default."""
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise TrainConfigError(f"{path}: expected a mapping of settings")
    data = {**data, **{k: v for k, v in overrides.items() if v is not None}}
    known = {f.name for f in fields(TrainConfig)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise TrainConfigError(f"{path}: unknown setting(s) {unknown}; known: {sorted(known)}")
    aug = data.pop("augment", None) or {}
    aug_known = {f.name for f in fields(AugmentConfig)}
    if set(aug) - aug_known:
        raise TrainConfigError(f"{path}: unknown augment setting(s) {sorted(set(aug) - aug_known)}")
    if "lowres_range" in aug:
        aug["lowres_range"] = tuple(aug["lowres_range"])
    return TrainConfig(**data, augment=AugmentConfig(**aug))
