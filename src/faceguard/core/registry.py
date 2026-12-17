"""Maps the names used in YAML files to the code that builds each stage."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from faceguard.core.stage import Stage

# A factory receives the stage's instance name and its `params` from the YAML file.
StageFactory = Callable[[str, Mapping[str, Any]], Stage]


class UnknownStageError(KeyError):
    """A config names a stage type that nothing has registered."""


class Registry:
    def __init__(self) -> None:
        self._factories: dict[str, StageFactory] = {}

    def register(self, kind: str) -> Callable[[StageFactory], StageFactory]:
        """Decorator: `@REGISTRY.register("liveness")` on a factory function or class."""

        def decorator(factory: StageFactory) -> StageFactory:
            if kind in self._factories:
                raise ValueError(f"stage type {kind!r} is already registered")
            self._factories[kind] = factory
            return factory

        return decorator

    def __contains__(self, kind: str) -> bool:
        return kind in self._factories

    def kinds(self) -> list[str]:
        return sorted(self._factories)

    def build(self, kind: str, name: str, params: Mapping[str, Any]) -> Stage:
        try:
            factory = self._factories[kind]
        except KeyError:
            raise UnknownStageError(
                f"unknown stage type {kind!r}; registered: {', '.join(self.kinds()) or 'none'}"
            ) from None
        return factory(name, params)


REGISTRY = Registry()
