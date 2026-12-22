"""Emotion stage (optional): the most likely of seven expressions on the face crop.

Uses the lighting-corrected crop when there is one. The model is ``emotion.onnx`` made by
``faceguard train emotion``. Expressions are a rough guide: the model was trained on 48 x 48 web
photos and is about as accurate as people agree with each other on those (see the model card).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from faceguard import assets
from faceguard.core.crops import face_crop
from faceguard.core.registry import REGISTRY
from faceguard.core.stage import StageOutput
from faceguard.core.types import Context
from faceguard.emotion import EMOJI, EMOTIONS, preprocess, softmax

MODEL_FILE = "emotion.onnx"


@dataclass(frozen=True, slots=True)
class EmotionResult:
    label: str
    confidence: float
    probabilities: dict[str, float]

    @property
    def emoji(self) -> str:
        return EMOJI[self.label]


class EmotionStage:
    """Pipeline stage ``emotion``."""

    def __init__(
        self,
        name: str = "emotion",
        *,
        models_dir: str | Path | None = None,
        threads: int = 1,
        predictor: Any = None,
    ) -> None:
        self.name = name
        if predictor is None:
            import onnxruntime as ort

            path = assets.models_dir(models_dir) / MODEL_FILE
            if not path.is_file():
                raise FileNotFoundError(
                    f"{MODEL_FILE} not found in {path.parent}. "
                    "Train it with `faceguard train emotion`."
                )
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
            predictor = lambda x: session.run(None, {"face": x})[0]  # noqa: E731
        self._predict = predictor

    def run(self, ctx: Context) -> StageOutput:
        crop = face_crop(ctx)
        if crop is None:
            return StageOutput(result=None)
        probabilities = softmax(np.asarray(self._predict(preprocess(crop)), dtype=np.float32))[0]
        best = int(probabilities.argmax())
        return StageOutput(
            result=EmotionResult(
                label=EMOTIONS[best],
                confidence=float(probabilities[best]),
                probabilities={e: float(p) for e, p in zip(EMOTIONS, probabilities, strict=True)},
            )
        )


@REGISTRY.register("emotion")
def build_emotion(name: str, params: Mapping[str, Any]) -> EmotionStage:
    return EmotionStage(name, **params)
