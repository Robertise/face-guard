"""Front-end stage: find the face, its landmarks, and an aligned 112 x 112 crop.

Every later stage starts from this result. It runs two MediaPipe models:

* the **face detector** (BlazeFace short-range) gives the face box. The liveness crop is
  calibrated to exactly this box, so it is the same model the old code used;
* the **face landmarker** gives 478 mesh points. Five of them (eyes, nose, mouth corners) drive the
  alignment in :mod:`faceguard.core.align`.

`mediapipe` is imported when a stage is built, not when this module is imported, so the pipeline
framework and its tests work without the ``runtime`` extra installed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from faceguard import assets
from faceguard.core.align import (
    TEMPLATE_SIZE,
    Alignment,
    align_face,
    landmarks_from_mesh,
)
from faceguard.core.registry import REGISTRY
from faceguard.core.stage import StageOutput
from faceguard.core.types import Context

DETECTOR_MODEL = "blaze_face_short_range.tflite"
LANDMARKER_MODEL = "face_landmarker.task"


@dataclass(frozen=True, slots=True)
class FaceBox:
    """Face rectangle in frame pixels, as the detector reports it, with its confidence."""

    x: int
    y: int
    width: int
    height: int
    score: float

    def as_xywh(self) -> list[int]:
        return [self.x, self.y, self.width, self.height]


@dataclass(frozen=True, slots=True)
class FrontEndResult:
    """What the front-end found in one frame.

    ``landmarks``, ``mesh``, ``alignment`` and ``aligned`` are None when the landmarker found no
    face that matches the detector's box. Stages that need them must stop the run themselves.
    """

    box: FaceBox
    faces_detected: int
    landmarks: np.ndarray | None = None  # (5, 2) pixels: eyes, nose, mouth corners
    mesh: np.ndarray | None = None  # (478, 3) normalised x, y, z
    alignment: Alignment | None = None
    aligned: np.ndarray | None = None  # (size, size, 3) BGR uint8


def match_face(box: FaceBox, candidates: list[np.ndarray]) -> int | None:
    """Index of the candidate whose five landmarks sit inside ``box``, nearest its centre.

    The detector and the landmarker run separately, so with several people in view they could
    each pick a different face. Matching by position keeps the box and the landmarks on one face.
    """
    centre = np.array([box.x + box.width / 2, box.y + box.height / 2])
    best, best_distance = None, np.inf
    for index, points in enumerate(candidates):
        mean = points.mean(axis=0)
        inside = box.x <= mean[0] <= box.x + box.width and box.y <= mean[1] <= box.y + box.height
        distance = float(np.linalg.norm(mean - centre))
        if inside and distance < best_distance:
            best, best_distance = index, distance
    return best


class FaceFrontEnd:
    """Pipeline stage ``frontend``."""

    def __init__(
        self,
        name: str = "frontend",
        *,
        models_dir: str | Path | None = None,
        min_detection_confidence: float = 0.5,
        max_faces: int = 3,
        align: bool = True,
        align_size: int = TEMPLATE_SIZE,
    ) -> None:
        if not 0.0 < min_detection_confidence <= 1.0:
            raise ValueError("min_detection_confidence must be in (0, 1]")
        if max_faces < 1:
            raise ValueError("max_faces must be at least 1")
        if align_size < 16:
            raise ValueError("align_size must be at least 16")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:
            raise RuntimeError(
                "the front-end needs mediapipe; install it with: pip install 'faceguard[runtime]'"
            ) from exc

        self.name = name
        self._align = align
        self._size = align_size
        self._mp = mp
        detector_path = assets.require(DETECTOR_MODEL, models_dir)
        landmarker_path = assets.require(LANDMARKER_MODEL, models_dir)
        self._detector = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(detector_path)),
                min_detection_confidence=min_detection_confidence,
                running_mode=vision.RunningMode.IMAGE,
            )
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(landmarker_path)),
                num_faces=max_faces,
                running_mode=vision.RunningMode.IMAGE,
            )
        )

    def close(self) -> None:
        """Release the two models. Safe to call twice."""
        for model in (self._detector, self._landmarker):
            model.close()

    def run(self, ctx: Context) -> StageOutput:
        image = ctx.frame.image
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"expected a BGR uint8 image, got {image.dtype} {image.shape}")
        height, width = image.shape[:2]
        rgb = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(image[:, :, ::-1]),
        )

        detections = self._detector.detect(rgb).detections
        if not detections:
            return StageOutput(result=None, stop="no_face")
        best = max(detections, key=lambda d: d.categories[0].score)
        rect = best.bounding_box
        box = FaceBox(
            x=max(0, rect.origin_x),
            y=max(0, rect.origin_y),
            width=rect.width,
            height=rect.height,
            score=float(best.categories[0].score),
        )

        meshes = [
            np.array([[p.x, p.y, p.z] for p in face])
            for face in self._landmarker.detect(rgb).face_landmarks
        ]
        points = [landmarks_from_mesh(mesh, width, height) for mesh in meshes]
        chosen = match_face(box, points)
        if chosen is None:
            return StageOutput(result=FrontEndResult(box=box, faces_detected=len(detections)))

        aligned, alignment = (None, None)
        if self._align:
            aligned, alignment = align_face(image, points[chosen], self._size)
        return StageOutput(
            result=FrontEndResult(
                box=box,
                faces_detected=len(detections),
                landmarks=points[chosen],
                mesh=meshes[chosen],
                alignment=alignment,
                aligned=aligned,
            )
        )


@REGISTRY.register("frontend")
def build_frontend(name: str, params: Mapping[str, Any]) -> FaceFrontEnd:
    return FaceFrontEnd(name, **params)
