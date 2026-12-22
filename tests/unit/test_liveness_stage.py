"""The liveness stage, driven by a fake model so every decision can be set up exactly."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from faceguard.core import REGISTRY, Context, Frame, Pipeline
from faceguard.liveness import GateStatus
from faceguard.stages.frontend import FaceBox
from faceguard.stages.liveness import LivenessResult, LivenessStage, softmax

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
GOOD_BOX = FaceBox(x=250, y=156, width=159, height=159, score=0.96)  # 25 % of the frame width


class FakeModel:
    """Returns logits that make softmax give a chosen probability of 'live'."""

    def __init__(self, p_live: float = 0.9) -> None:
        self.p_live = p_live
        self.calls = 0
        self.last_shape: tuple[int, ...] | None = None

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        self.calls += 1
        self.last_shape = batch.shape
        return np.array([np.log(self.p_live / (1 - self.p_live)), 0.0])


def _ctx(box: FaceBox | None = GOOD_BOX, t: float = 1.0, image: np.ndarray = FRAME) -> Context:
    ctx = Context(frame=Frame(image=image, timestamp=t))
    ctx.results["frontend"] = None if box is None else SimpleNamespace(box=box)
    return ctx


def _stage(model: FakeModel | None = None, **kwargs) -> tuple[LivenessStage, FakeModel]:
    model = model or FakeModel()
    return LivenessStage(predictor=model, **kwargs), model


def test_softmax_is_a_probability_and_stable_for_large_logits() -> None:
    assert softmax(np.array([0.0, 0.0])).tolist() == [0.5, 0.5]
    out = softmax(np.array([1000.0, 0.0]))
    assert out[0] == pytest.approx(1.0) and np.isfinite(out).all()


def test_registered_under_its_name() -> None:
    assert "liveness" in REGISTRY


def test_the_model_gets_an_80x80_rgb_batch() -> None:
    stage, model = _stage()
    stage.run(_ctx())
    assert model.last_shape == (1, 3, 80, 80)


def test_a_live_face_is_real_after_min_frames_and_the_run_continues() -> None:
    stage, _ = _stage(FakeModel(0.9))
    first = stage.run(_ctx(t=0.0))
    second = stage.run(_ctx(t=0.1))
    third = stage.run(_ctx(t=0.2))
    assert (first.result.label, first.stop) == ("Checking", "checking")
    assert (second.result.label, second.stop) == ("Checking", "checking")
    assert (third.result.label, third.stop) == ("Real", None)
    assert third.result.is_real and third.result.p_live == pytest.approx(0.9)
    assert third.result.score == pytest.approx(0.9)
    assert isinstance(third.result, LivenessResult)


def test_a_spoof_is_fake_and_stops_the_run() -> None:
    stage, _ = _stage(FakeModel(0.01))
    outputs = [stage.run(_ctx(t=i * 0.1)) for i in range(3)]
    assert outputs[-1].result.label == "Fake"
    assert outputs[-1].stop == "spoof"
    assert not outputs[-1].result.is_real


@pytest.mark.parametrize(
    ("width", "label", "stop", "gate"),
    [
        (100, "Move closer", "move_closer", GateStatus.TOO_FAR),  # 100 / 640 = 0.16 < 0.22
        (500, "Move back", "move_back", GateStatus.TOO_CLOSE),  # 500 / 640 = 0.78 > 0.70
    ],
)
def test_the_gate_refuses_wrong_distances_without_touching_the_smoother(
    width: int, label: str, stop: str, gate: GateStatus
) -> None:
    stage, model = _stage(FakeModel(0.9))
    box = FaceBox(x=100, y=100, width=width, height=width, score=0.9)
    out = stage.run(_ctx(box))
    assert (out.result.label, out.stop, out.result.gate) == (label, stop, gate)
    assert out.result.p_live == pytest.approx(0.9)  # still measured, for display
    assert not stage.smoother.history
    assert model.calls == 1


def test_the_gate_can_be_switched_off() -> None:
    stage, _ = _stage(FakeModel(0.9), gate={"enabled": False})
    box = FaceBox(x=100, y=100, width=100, height=100, score=0.9)
    assert stage.run(_ctx(box)).result.gate is GateStatus.OK


def test_without_smoothing_the_single_frame_threshold_decides() -> None:
    stage, _ = _stage(FakeModel(0.20), smoothing={"enabled": False})  # threshold is 0.1678
    out = stage.run(_ctx())
    assert (out.result.label, out.stop, out.result.raw_is_real) == ("Real", None, True)
    stage, _ = _stage(FakeModel(0.10), smoothing={"enabled": False})
    out = stage.run(_ctx())
    assert (out.result.label, out.stop, out.result.raw_is_real) == ("Fake", "spoof", False)


def test_raw_decision_uses_the_threshold_even_while_smoothing_decides() -> None:
    stage, _ = _stage(FakeModel(0.17), threshold=0.1678)
    assert stage.run(_ctx(t=0.0)).result.raw_is_real is True
    stage, _ = _stage(FakeModel(0.16), threshold=0.1678)
    assert stage.run(_ctx(t=0.0)).result.raw_is_real is False


def test_a_missing_frontend_result_is_an_error() -> None:
    stage, _ = _stage()
    with pytest.raises(RuntimeError, match="frontend"):
        stage.run(Context(frame=Frame(image=FRAME, timestamp=1.0)))


def test_a_box_outside_the_frame_counts_as_no_face() -> None:
    stage, model = _stage()
    outside = FaceBox(x=900, y=10, width=100, height=100, score=0.9)
    out = stage.run(_ctx(outside))
    assert (out.result, out.stop) == (None, "no_face")
    assert model.calls == 0


def test_a_zero_timestamp_means_unset_and_the_clock_is_used() -> None:
    ticks = iter([10.0, 10.1, 15.0])  # the third frame comes 4.9 s late, longer than reset_s
    stage, _ = _stage(FakeModel(0.9), clock=lambda: next(ticks))
    outputs = [stage.run(_ctx(t=0.0)) for _ in range(3)]
    assert outputs[-1].result.label == "Checking"  # the late frame restarted the window
    # With real timestamps all at 0.0 the three frames would have counted as simultaneous.


def test_the_face_box_reaches_the_smoother_so_a_jump_restarts_the_check() -> None:
    stage, _ = _stage(FakeModel(0.9))
    for t in (0.0, 0.1, 0.2):
        stage.run(_ctx(FaceBox(250, 156, 159, 159, 0.9), t=t))
    assert stage.smoother.state == "Real"
    far_away = FaceBox(x=450, y=156, width=159, height=159, score=0.9)  # centre moved 200 px
    assert stage.run(_ctx(far_away, t=0.3)).result.label == "Checking"


def test_a_returning_face_is_judged_afresh_after_a_long_absence() -> None:
    stage, _ = _stage(FakeModel(0.9))
    for t in (0.0, 0.1, 0.2):
        stage.run(_ctx(t=t))
    assert stage.smoother.state == "Real"
    stage.observe_absence(3.0)  # no face for 2.8 s, longer than reset_s
    assert stage.run(_ctx(t=3.1)).result.label == "Checking"


def test_reset_forgets_the_window() -> None:
    stage, _ = _stage(FakeModel(0.9))
    for t in (0.0, 0.1, 0.2):
        stage.run(_ctx(t=t))
    stage.reset()
    assert stage.run(_ctx(t=0.3)).result.label == "Checking"


class _FrontEndStandIn:
    """Takes the place of the real front-end stage so the pipeline can feed the liveness stage."""

    name = "frontend"

    def run(self, ctx: Context):
        return SimpleNamespace(result=SimpleNamespace(box=GOOD_BOX), stop=None)


def test_it_runs_inside_a_pipeline_and_a_pending_check_stops_the_run() -> None:
    stage, _ = _stage(FakeModel(0.9))
    ctx = Pipeline([_FrontEndStandIn(), stage]).run(Frame(image=FRAME, timestamp=5.0))
    assert ctx.results["liveness"].label == "Checking"
    assert ctx.stop is not None and (ctx.stop.stage, ctx.stop.reason) == ("liveness", "checking")


def test_settings_are_validated_and_the_model_file_must_exist(tmp_path) -> None:
    with pytest.raises(ValueError):
        LivenessStage(predictor=FakeModel(), threshold=1.5)
    with pytest.raises(ValueError):
        LivenessStage(predictor=FakeModel(), live_index=2)
    with pytest.raises(ValueError):
        LivenessStage(predictor=FakeModel(), gate={"min_ratio": 0.9, "max_ratio": 0.5})
    with pytest.raises(ValueError):
        LivenessStage(predictor=FakeModel(), smoothing={"t_on": 0.1, "t_off": 0.2})
    with pytest.raises(FileNotFoundError, match="faceguard export liveness"):
        LivenessStage(models_dir=tmp_path)


def test_yaml_style_params_reach_the_settings() -> None:
    stage = REGISTRY.build(
        "liveness",
        "liveness",
        {
            "predictor": FakeModel(0.9),
            "crop": {"scale_w": 1.0, "scale_h": 1.0, "shift_x": 0, "shift_y": 0},
            "smoothing": {"min_frames": 1},
            "gate": {"min_ratio": 0.1},
        },
    )
    assert stage.run(_ctx(t=0.0)).result.label == "Real"  # min_frames=1 decides at once
