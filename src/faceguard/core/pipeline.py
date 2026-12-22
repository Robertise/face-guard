"""Runs stages in order, times each one, and stops early when a stage asks."""

from __future__ import annotations

import time
from collections.abc import Sequence

from faceguard.core.config import PipelineConfig
from faceguard.core.registry import REGISTRY, Registry
from faceguard.core.stage import Stage
from faceguard.core.types import Context, Frame, Stop


class StageError(RuntimeError):
    """A stage raised an exception; the message names the stage."""


class Pipeline:
    def __init__(self, stages: Sequence[Stage]) -> None:
        names = [s.name for s in stages]
        if len(set(names)) != len(names):
            raise ValueError(f"stage names must be unique, got {names}")
        self.stages = list(stages)

    @classmethod
    def from_config(cls, config: PipelineConfig, registry: Registry = REGISTRY) -> Pipeline:
        built = [
            registry.build(spec.use, spec.name, spec.params)
            for spec in config.stages
            if spec.enabled
        ]
        return cls(built)

    def run(self, frame: Frame) -> Context:
        ctx = Context(frame=frame)
        for stage in self.stages:
            start = time.perf_counter()
            try:
                output = stage.run(ctx)
            except Exception as exc:
                raise StageError(f"stage {stage.name!r} failed: {exc}") from exc
            ctx.timings_ms[stage.name] = (time.perf_counter() - start) * 1000.0
            ctx.results[stage.name] = output.result
            if output.stop is not None:
                ctx.stop = Stop(stage=stage.name, reason=output.stop)
                break
        return ctx
