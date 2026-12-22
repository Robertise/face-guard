"""The contract every pipeline stage follows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from faceguard.core.types import Context


@dataclass(frozen=True, slots=True)
class StageOutput:
    """What a stage returns: its result, and optionally a reason to stop the run."""

    result: Any = None
    stop: str | None = None


@runtime_checkable
class Stage(Protocol):
    """A unit of work with a unique name and one method.

    `run` must not change the context. The pipeline stores `StageOutput.result` under `name`.
    """

    name: str

    def run(self, ctx: Context) -> StageOutput: ...
