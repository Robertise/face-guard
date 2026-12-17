"""The small framework every stage plugs into: types, stage contract, registry, pipeline, config."""

from faceguard.core.config import ConfigError, PipelineConfig, StageSpec, load_pipeline_config
from faceguard.core.pipeline import Pipeline, StageError
from faceguard.core.registry import REGISTRY, Registry, UnknownStageError
from faceguard.core.stage import Stage, StageOutput
from faceguard.core.types import Context, Frame, Stop

__all__ = [
    "REGISTRY",
    "ConfigError",
    "Context",
    "Frame",
    "Pipeline",
    "PipelineConfig",
    "Registry",
    "Stage",
    "StageError",
    "StageOutput",
    "StageSpec",
    "Stop",
    "UnknownStageError",
    "load_pipeline_config",
]
