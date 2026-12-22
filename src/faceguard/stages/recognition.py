"""Recognition stage: turn the aligned face into an embedding with one of the four models.

The model is chosen by name in the pipeline config (``params: {model: r1}``). The presets
``fast`` (r1) and ``accurate`` (r2) are accepted too:

====  =========================================================  ==============================
name  what it is                                                 file in the models folder
====  =========================================================  ==============================
r1    our light MobileFaceNet-style model (the default)          ``r1.onnx``
r2    our IResNet-50 model (more accurate)                        ``r2.onnx``
p1    pretrained InsightFace buffalo_l (reference)                ``p1_buffalo_l.onnx``
p2    pretrained AdaFace IR-101 (reference)                       ``p2_adaface_ir101.onnx``
====  =========================================================  ==============================

r1 and r2 are made by `faceguard export recognition`. p1 comes from `faceguard setup
--with-pretrained`; p2 from `scripts/train/convert_p2.py`. P1 and P2 are for comparison only:
their licences forbid commercial use, so they are never part of a default install.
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
from faceguard.recognition.embedders import Embedder, OnnxEmbedder

MODEL_FILES = {
    "r1": "r1.onnx",
    "r2": "r2.onnx",
    "p1": "p1_buffalo_l.onnx",
    "p2": "p2_adaface_ir101.onnx",
}


# Presets: the config can ask for "fast" or "accurate" instead of a model name. The rule for the
# default was fixed before training: the most accurate of our models that needs at most 80 ms per
# face on one CPU thread. R2 does not meet it on a laptop, so the default is R1.
ALIASES = {"fast": "r1", "accurate": "r2"}


@dataclass(frozen=True, slots=True)
class Embedding:
    """The face's embedding: a unit vector, and the name of the model that produced it."""

    vector: np.ndarray
    model: str


def resolve_model(model: str) -> str:
    """The model behind a preset (``fast`` is r1, ``accurate`` is r2); other names are unchanged."""
    return ALIASES.get(model, model)


def model_path(model: str, models_dir: str | Path | None = None) -> Path:
    try:
        file = MODEL_FILES[resolve_model(model)]
    except KeyError:
        raise ValueError(
            f"unknown recognition model {model!r}; choose one of {sorted(MODEL_FILES)}"
        ) from None
    return assets.models_dir(models_dir) / file


class RecognitionStage:
    """Pipeline stage ``recognition``."""

    def __init__(
        self,
        name: str = "recognition",
        *,
        model: str = "r1",
        models_dir: str | Path | None = None,
        threads: int = 1,
        embedder: Embedder | None = None,
    ) -> None:
        if threads < 1:
            raise ValueError("threads must be at least 1")
        self.name = name
        self.model = model = resolve_model(model)
        if embedder is None:
            path = model_path(model, models_dir)
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path.name} not found in {path.parent}. {_how_to_get(model)}"
                )
            embedder = OnnxEmbedder(path, threads=threads, name=model)
        self._embed = embedder

    def embed_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        """The embedding (unit vector) of one aligned 112 x 112 BGR crop."""
        rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])
        return self._embed(rgb[None])[0]

    def run(self, ctx: Context) -> StageOutput:
        front = ctx.results.get("frontend")
        if front is None:
            raise RuntimeError(
                "the recognition stage needs a `frontend` result: run frontend first"
            )
        crop = face_crop(ctx)  # the lighting stage's corrected crop when there is one
        if crop is None:
            return StageOutput(result=None, stop="no_landmarks")
        return StageOutput(result=Embedding(vector=self.embed_crop(crop), model=self.model))


def _how_to_get(model: str) -> str:
    if model in ("r1", "r2"):
        return "Create it with `faceguard export recognition` from a trained checkpoint."
    if model == "p1":
        return "Download it with `faceguard setup --with-pretrained`."
    return "Create it with `python scripts/train/convert_p2.py` (needs a Hugging Face login)."


@REGISTRY.register("recognition")
def build_recognition(name: str, params: Mapping[str, Any]) -> RecognitionStage:
    return RecognitionStage(name, **params)
