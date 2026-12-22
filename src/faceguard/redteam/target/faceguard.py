"""The systems the transfer check compares: FaceGuard's own recognizers and the coursework one.

:class:`FaceGuardTarget` is the shipped path: MediaPipe front-end, five-point alignment, then an
ONNX recognizer (R1, R2 or the pretrained P1). :class:`LegacyTarget` is the coursework path the
stored attacks were optimised against: padded box crop, old enhancer, ``method3``. It is the
positive control of the transfer check: if an attack fails there, the replay itself is broken.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from faceguard.core import Context, Frame
from faceguard.recognition.embedders import Embedder, OnnxEmbedder
from faceguard.stages.frontend import FaceFrontEnd, FrontEndResult


class SharedFrontEnd:
    """The front-end with a one-frame memory, so several recognizers do not repeat its work."""

    def __init__(self, models_dir: str | Path | None = None, stage: FaceFrontEnd | None = None):
        self._stage = stage or FaceFrontEnd(models_dir=models_dir)
        self._frame: np.ndarray | None = None
        self._result: FrontEndResult | None = None

    def __call__(self, frame_bgr: np.ndarray) -> FrontEndResult | None:
        if frame_bgr is not self._frame:
            self._result = self._stage.run(Context(frame=Frame(image=frame_bgr))).result
            self._frame = frame_bgr
        return self._result


class FaceGuardTarget:
    """FaceGuard's recognition path with one of its models."""

    def __init__(
        self,
        name: str,
        threshold: float,
        front: SharedFrontEnd,
        *,
        models_dir: str | Path | None = None,
        threads: int = 1,
        embedder: Embedder | None = None,
    ) -> None:
        if embedder is None:
            from faceguard.stages.recognition import model_path

            embedder = OnnxEmbedder(model_path(name, models_dir), threads=threads, name=name)
        self.name = name
        self.threshold = threshold
        self._front = front
        self._embed = embedder

    def embed(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        result = self._front(frame_bgr)
        if result is None or result.aligned is None:
            return None
        rgb = np.ascontiguousarray(result.aligned[:, :, ::-1])
        return self._embed(rgb[None])[0]


class LegacyTarget:
    """The coursework recognizer behind its own crop and lighting enhancer."""

    def __init__(self, checkpoint: str | Path | None = None, threshold: float = 0.5) -> None:
        from faceguard.redteam import config
        from faceguard.redteam.target import faces
        from faceguard.redteam.target.legacy import LegacyRecognizer

        self.name = "old"
        self.threshold = threshold
        self._faces = faces
        self._detector = faces.FaceDetector()
        self._recognizer = LegacyRecognizer(
            threshold=threshold,
            ckpt_path=str(checkpoint or config.recognizer_checkpoint()),
            strict=True,
        )

    def embed(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        box = self._detector.detect(frame_bgr)
        if box is None:
            return None
        face, _ = self._faces.enhance(self._faces.crop(frame_bgr, box))
        if face.size == 0:
            return None
        vector = np.asarray(self._recognizer.extract_embedding(face), dtype=np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-12)
