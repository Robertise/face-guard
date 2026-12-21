"""Lighting stage: brighten a face that is too dark, or tone down one that is too bright.

It looks at the aligned crop from the front-end. A normally lit face is passed on untouched (the
stage reports ``applied=False`` and no new image). A badly exposed one is corrected with the chosen
method and the corrected crop goes to recognition and emotion (see :mod:`faceguard.core.crops`).
Liveness runs earlier on the original frame and never sees the correction.

Methods (``faceguard eval lighting`` measures them on faces made too dark or too bright):

=============  ===========================================================================
``gamma``      one power curve on brightness, colour balance unchanged
``clahe``      local contrast equalisation on the lightness channel
``gamma_clahe`` the two in turn
``zerodce``    the learned curve network (needs ``models/lighting.onnx``)
``none``       only measure and report the condition; the face is left as it is
``auto``       the method the evaluation picked: ``none`` (see below)
=============  ===========================================================================

Why ``auto`` is ``none``: on 1,000 LFW pairs the pretrained P1 recognizer lost at most 1.6 points
of accuracy when faces were made 20 times darker (3.2 when 8 times brighter), and none of the four
methods beat "do nothing" on average (``results/lighting/eval_dev_p1``). The fixed rule
(``pick_method``) therefore ships ``none``: the stage still reports ``dark``/``bright`` so the app
can ask for better light, without altering the face. The choice is made again for R1 and R2
once they are trained.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from faceguard import assets
from faceguard.core.registry import REGISTRY
from faceguard.core.stage import StageOutput
from faceguard.core.types import Context
from faceguard.lighting import METHODS, LightingStats, Thresholds, classify, measure

MODEL_FILE = "lighting.onnx"
CHOICES = ("auto", "none", *METHODS, "zerodce")
DEFAULT_METHOD = "none"  # what `auto` means: the evaluation found no method better than none


@dataclass(frozen=True, slots=True)
class LightingResult:
    """``image`` is the corrected BGR crop, or None when nothing was changed."""

    condition: str  # normal, dark or bright
    applied: bool
    method: str | None
    before: LightingStats
    after: LightingStats | None
    image: np.ndarray | None


class OnnxEnhancer:
    """The learned enhancer, run with ONNX Runtime on the CPU."""

    def __init__(self, path: str | Path, threads: int = 1) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, image_rgb: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(image_rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
        y = self._session.run(None, {"image": x})[0][0]
        return np.clip(np.round(y.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)


class LightingStage:
    """Pipeline stage ``lighting``."""

    def __init__(
        self,
        name: str = "lighting",
        *,
        method: str = "auto",
        models_dir: str | Path | None = None,
        threads: int = 1,
        thresholds: Thresholds | None = None,
        enhancer: Any = None,
    ) -> None:
        if method not in CHOICES:
            raise ValueError(f"unknown lighting method {method!r}; choose one of {list(CHOICES)}")
        self.name = name
        self.thresholds = thresholds or Thresholds()
        path = assets.models_dir(models_dir) / MODEL_FILE
        if enhancer is None and method == "zerodce" and path.is_file():
            enhancer = OnnxEnhancer(path, threads=threads)
        if method == "zerodce" and enhancer is None:
            raise FileNotFoundError(
                f"{MODEL_FILE} not found in {path.parent}. "
                "Train it with `faceguard train lighting`."
            )
        if method == "auto":
            method = DEFAULT_METHOD
        self.method = method
        self._enhancer = enhancer

    def _fix(self, rgb: np.ndarray) -> np.ndarray:
        if self.method == "zerodce":
            return self._enhancer(rgb)
        return METHODS[self.method](rgb)

    def run(self, ctx: Context) -> StageOutput:
        front = ctx.results.get("frontend")
        if front is None:
            raise RuntimeError("the lighting stage needs a `frontend` result: run frontend first")
        if front.aligned is None:
            return StageOutput(result=None)
        rgb = np.ascontiguousarray(front.aligned[:, :, ::-1])
        before = measure(rgb)
        condition = classify(before, self.thresholds)
        if condition == "normal" or self.method == "none":
            return StageOutput(
                result=LightingResult(condition, False, None, before, None, image=None)
            )
        fixed = self._fix(rgb)
        return StageOutput(
            result=LightingResult(
                condition=condition,
                applied=True,
                method=self.method,
                before=before,
                after=measure(fixed),
                image=np.ascontiguousarray(fixed[:, :, ::-1]),
            )
        )


@REGISTRY.register("lighting")
def build_lighting(name: str, params: Mapping[str, Any]) -> LightingStage:
    params = dict(params)
    if "thresholds" in params:
        params["thresholds"] = Thresholds(**params["thresholds"])
    return LightingStage(name, **params)
