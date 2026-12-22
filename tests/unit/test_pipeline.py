import numpy as np
import pytest

from faceguard.core import Frame, Pipeline, Registry, StageError, StageOutput, load_pipeline_config
from faceguard.core.config import parse_pipeline_config


class Fake:
    def __init__(self, name, output=None, boom=False):
        self.name = name
        self._output = output or StageOutput(result=name.upper())
        self._boom = boom

    def run(self, ctx):
        if self._boom:
            raise ValueError("bad frame")
        return self._output


@pytest.fixture
def frame():
    return Frame(image=np.zeros((4, 4, 3), dtype=np.uint8))


def test_stages_run_in_order_and_store_results_and_timings(frame):
    ctx = Pipeline([Fake("a"), Fake("b")]).run(frame)
    assert list(ctx.results) == ["a", "b"]
    assert ctx.results["b"] == "B"
    assert set(ctx.timings_ms) == {"a", "b"}
    assert ctx.total_ms >= 0
    assert ctx.stop is None


def test_a_stop_ends_the_run_and_names_the_stage(frame):
    stopper = Fake("liveness", StageOutput(result="spoof", stop="spoof detected"))
    ctx = Pipeline([Fake("frontend"), stopper, Fake("recognition")]).run(frame)
    assert "recognition" not in ctx.results
    assert ctx.results["liveness"] == "spoof"
    assert (ctx.stop.stage, ctx.stop.reason) == ("liveness", "spoof detected")


def test_a_failing_stage_is_reported_by_name(frame):
    with pytest.raises(StageError, match="'b' failed: bad frame"):
        Pipeline([Fake("a"), Fake("b", boom=True)]).run(frame)


def test_duplicate_stage_names_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        Pipeline([Fake("a"), Fake("a")])


def test_pipeline_is_built_from_config_and_skips_disabled(frame):
    registry = Registry()
    registry.register("fake")(lambda name, params: Fake(name, StageOutput(result=params.get("v"))))
    cfg = parse_pipeline_config(
        {
            "version": 1,
            "stages": [
                {"name": "one", "use": "fake", "params": {"v": 1}},
                {"name": "two", "use": "fake", "enabled": False},
                {"name": "three", "use": "fake", "params": {"v": 3}},
            ],
        }
    )
    ctx = Pipeline.from_config(cfg, registry).run(frame)
    assert ctx.results == {"one": 1, "three": 3}


def test_the_shipped_pipeline_yaml_is_valid():
    cfg = load_pipeline_config("configs/pipeline.yaml")
    names = [s.name for s in cfg.stages]
    assert names[:2] == ["frontend", "liveness"]
    assert names == ["frontend", "liveness", "headpose", "lighting", "emotion", "recognition"]
    assert next(s for s in cfg.stages if s.name == "emotion").enabled is False
