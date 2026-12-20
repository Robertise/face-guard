"""Liveness stage: is the face in front of the camera a live person, or a photo or screen?

Per frame it crops the calibrated region around the front-end's face box, asks the model for the
probability of "live", checks the face is a sensible distance away, and smooths the answer over the
last second and a half. Only a smoothed ``Real`` lets the run continue to recognition.

The model is an ONNX file (``faceguard export liveness`` creates it from the training checkpoint),
run with ONNX Runtime on the CPU. The decision logic is the same as in the original project:
``backend.processing._liveness_decision``.

Frame times: the smoother works in seconds, so ``Frame.timestamp`` must be a clock that only goes
up (for example ``time.monotonic()``). A timestamp of 0.0 means "not set" and the stage then reads
its own clock.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from faceguard import assets
from faceguard.core.registry import REGISTRY
from faceguard.core.stage import StageOutput
from faceguard.core.types import Context
from faceguard.liveness import (
    CropSettings,
    GateStatus,
    LivenessSmoother,
    State,
    crop_face,
    face_size_status,
    preprocess,
)

MODEL_FILE = "liveness.onnx"
# The three Run 3 settings below are the ones saved with the trained checkpoint.
DEFAULT_THRESHOLD = 0.1678
DEFAULT_GATE = {"enabled": True, "min_ratio": 0.22, "max_ratio": 0.70}
DEFAULT_SMOOTHING = {
    "enabled": True,
    "window_s": 1.5,
    "t_on": 0.20,
    "t_off": 0.05,
    "min_frames": 3,
    "reset_s": 1.0,
    "jump_ratio": 0.5,
}

# What the stage reports when it asks the run to stop, per outcome.
STOP_REASONS = {
    "Move closer": "move_closer",
    "Move back": "move_back",
    State.CHECKING.value: "checking",
    State.FAKE.value: "spoof",
}

Predictor = Callable[[np.ndarray], np.ndarray]  # (1, 3, 80, 80) float32 -> logits (2,)


@dataclass(frozen=True, slots=True)
class LivenessResult:
    """The outcome for one frame.

    ``label`` is what a user interface shows: Real, Fake, Checking, Move closer or Move back.
    ``score`` is the smoothed mean over the window (or ``p_live`` before the window has a mean).
    ``raw_is_real`` is the single-frame decision, ``p_live >= threshold``, kept for diagnostics.
    """

    label: str
    is_real: bool
    p_live: float
    score: float
    raw_is_real: bool
    gate: GateStatus


class OnnxPredictor:
    """Runs the exported model on the CPU and returns the two class logits."""

    def __init__(self, model_path: str | Path, threads: int = 1) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        return self._session.run(None, {self._input: batch})[0][0]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.asarray(logits, dtype=np.float64) - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


class LivenessStage:
    """Pipeline stage ``liveness``. Keeps the smoother's state between frames."""

    def __init__(
        self,
        name: str = "liveness",
        *,
        models_dir: str | Path | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        live_index: int = 0,
        crop: Mapping[str, float] | CropSettings | None = None,
        gate: Mapping[str, Any] | None = None,
        smoothing: Mapping[str, Any] | None = None,
        threads: int = 1,
        predictor: Predictor | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if live_index not in (0, 1):
            raise ValueError("live_index must be 0 or 1")
        if threads < 1:
            raise ValueError("threads must be at least 1")
        self.name = name
        self._threshold = threshold
        self._live_index = live_index
        self._crop = crop if isinstance(crop, CropSettings) else CropSettings(**(crop or {}))
        self._gate = {**DEFAULT_GATE, **(gate or {})}
        if not 0 <= self._gate["min_ratio"] <= self._gate["max_ratio"]:
            raise ValueError("gate needs 0 <= min_ratio <= max_ratio")
        smoothing_cfg = {**DEFAULT_SMOOTHING, **(smoothing or {})}
        self.smoother: LivenessSmoother | None = None
        if smoothing_cfg.pop("enabled"):
            self.smoother = LivenessSmoother(**smoothing_cfg)
        self._clock = clock

        if predictor is None:
            model_path = assets.models_dir(models_dir) / MODEL_FILE
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"{MODEL_FILE} not found in {model_path.parent}. "
                    "Create it with `faceguard export liveness`."
                )
            predictor = OnnxPredictor(model_path, threads=threads)
        self._predict = predictor

    @property
    def threshold(self) -> float:
        """Probability from which a single frame counts as real."""
        return self._threshold

    def reset(self) -> None:
        """Forget the smoothing window, for example when a new person starts."""
        if self.smoother is not None:
            self.smoother.reset()

    def observe_absence(self, t: float | None = None) -> None:
        """Tell the smoother that a frame had no face.

        The pipeline stops at the front-end when there is no face, so this stage never runs on
        such a frame. A caller that processes a stream (the app, the replay evaluation) calls this
        with the frame time, so a face that disappears and returns is judged afresh.
        """
        if self.smoother is not None:
            self.smoother.update(self._clock() if t is None else t, None, None)

    def p_live(self, face_bgr: np.ndarray) -> float:
        """Probability that an already-cropped face is live."""
        probs = softmax(self._predict(preprocess(face_bgr)))
        return float(probs[self._live_index])

    def run(self, ctx: Context) -> StageOutput:
        front = ctx.results.get("frontend")
        if front is None:
            raise RuntimeError("the liveness stage needs a `frontend` result: run frontend first")
        image = ctx.frame.image
        t = ctx.frame.timestamp or self._clock()
        box = front.box.as_xywh()

        face = crop_face(image, box, self._crop)
        if face is None:
            self.observe_absence(t)
            return StageOutput(result=None, stop="no_face")

        p = self.p_live(face)
        raw_is_real = p >= self._threshold

        gate = GateStatus.OK
        if self._gate["enabled"]:
            gate = face_size_status(
                box, image.shape[1], self._gate["min_ratio"], self._gate["max_ratio"]
            )
        if gate is not GateStatus.OK:
            label = "Move closer" if gate is GateStatus.TOO_FAR else "Move back"
            return self._output(label, False, p, p, raw_is_real, gate)

        if self.smoother is None:
            label = State.REAL.value if raw_is_real else State.FAKE.value
            return self._output(label, raw_is_real, p, p, raw_is_real, gate)

        state, mean = self.smoother.update(t, p, box)
        return self._output(
            state.value, state is State.REAL, p, p if mean is None else mean, raw_is_real, gate
        )

    def _output(
        self,
        label: str,
        is_real: bool,
        p: float,
        score: float,
        raw_is_real: bool,
        gate: GateStatus,
    ) -> StageOutput:
        result = LivenessResult(
            label=label, is_real=is_real, p_live=p, score=score, raw_is_real=raw_is_real, gate=gate
        )
        return StageOutput(result=result, stop=None if is_real else STOP_REASONS[label])


@REGISTRY.register("liveness")
def build_liveness(name: str, params: Mapping[str, Any]) -> LivenessStage:
    return LivenessStage(name, **params)
