"""Reads pipeline.yaml and checks its shape before anything is built."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_VERSION = 1
_TOP_KEYS = {"version", "stages"}
_STAGE_KEYS = {"name", "use", "enabled", "params"}


class ConfigError(ValueError):
    """The YAML file is not a valid pipeline description."""


@dataclass(frozen=True, slots=True)
class StageSpec:
    name: str  # unique label inside this pipeline
    use: str  # registry key; defaults to `name`
    enabled: bool = True
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    stages: tuple[StageSpec, ...]


def _check_keys(where: str, data: Mapping[str, Any], allowed: set[str]) -> None:
    extra = sorted(set(data) - allowed)
    if extra:
        raise ConfigError(f"{where}: unknown key(s) {extra}; allowed: {sorted(allowed)}")


def parse_pipeline_config(raw: Any) -> PipelineConfig:
    if not isinstance(raw, dict):
        raise ConfigError("the file must contain a mapping with 'version' and 'stages'")
    _check_keys("top level", raw, _TOP_KEYS)
    if raw.get("version") != SUPPORTED_VERSION:
        raise ConfigError(f"'version' must be {SUPPORTED_VERSION}, got {raw.get('version')!r}")
    items = raw.get("stages")
    if not isinstance(items, list) or not items:
        raise ConfigError("'stages' must be a non-empty list")

    specs: list[StageSpec] = []
    seen: set[str] = set()
    for i, item in enumerate(items):
        where = f"stages[{i}]"
        if not isinstance(item, dict):
            raise ConfigError(f"{where}: must be a mapping")
        _check_keys(where, item, _STAGE_KEYS)
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ConfigError(f"{where}: 'name' must be a non-empty string")
        if name in seen:
            raise ConfigError(f"{where}: duplicate stage name {name!r}")
        seen.add(name)
        use = item.get("use", name)
        enabled = item.get("enabled", True)
        params = item.get("params", {})
        if not isinstance(use, str) or not use:
            raise ConfigError(f"{where}: 'use' must be a non-empty string")
        if not isinstance(enabled, bool):
            raise ConfigError(f"{where}: 'enabled' must be true or false")
        if not isinstance(params, dict):
            raise ConfigError(f"{where}: 'params' must be a mapping")
        specs.append(StageSpec(name=name, use=use, enabled=enabled, params=params))
    return PipelineConfig(stages=tuple(specs))


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    return parse_pipeline_config(raw)
