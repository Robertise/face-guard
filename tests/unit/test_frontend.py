"""Front-end stage: pure logic always runs; the MediaPipe parts run when the models are present."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from faceguard import assets
from faceguard.core import REGISTRY, Context, Frame, Pipeline, Registry
from faceguard.core.align import ARCFACE_TEMPLATE
from faceguard.stages.frontend import (
    DETECTOR_MODEL,
    LANDMARKER_MODEL,
    FaceBox,
    FaceFrontEnd,
    FrontEndResult,
    match_face,
)

# A real frame from the author's recordings. `data/` is git-ignored, so on other machines
# (and in CI) the tests that need it are skipped.
REAL_FRAME = Path(__file__).resolve().parents[2] / "data/innovation/frames/owner/s1_day1/0000.jpg"
LEGACY_BOX = [250, 156, 159, 159]  # what the legacy mp.solutions detector returned for REAL_FRAME


def _models_ready() -> bool:
    folder = assets.models_dir()
    names = (DETECTOR_MODEL, LANDMARKER_MODEL)
    return all(assets.status(assets.get_asset(n), folder) == "ok" for n in names)


def _points_at(cx: float, cy: float) -> np.ndarray:
    return ARCFACE_TEMPLATE - ARCFACE_TEMPLATE.mean(axis=0) + np.array([cx, cy])


# ---- logic that needs no MediaPipe -------------------------------------------------------------


def test_frontend_is_registered_and_importing_it_needs_no_mediapipe() -> None:
    assert "frontend" in REGISTRY
    assert "frontend" not in Registry()


def test_match_face_picks_the_candidate_inside_the_box_nearest_its_centre() -> None:
    box = FaceBox(x=100, y=100, width=100, height=100, score=0.9)
    candidates = [_points_at(400, 100), _points_at(110, 190), _points_at(150, 150)]
    assert match_face(box, candidates) == 2


def test_match_face_ignores_faces_outside_the_box() -> None:
    box = FaceBox(x=100, y=100, width=100, height=100, score=0.9)
    assert match_face(box, [_points_at(400, 400), _points_at(20, 20)]) is None
    assert match_face(box, []) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_detection_confidence": 0.0},
        {"min_detection_confidence": 1.5},
        {"max_faces": 0},
        {"align_size": 4},
    ],
)
def test_bad_parameters_are_rejected_before_anything_is_loaded(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        FaceFrontEnd(**kwargs)


def test_box_exports_x_y_w_h() -> None:
    assert FaceBox(1, 2, 3, 4, 0.5).as_xywh() == [1, 2, 3, 4]


# ---- the real models ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stage():
    pytest.importorskip("mediapipe")
    if not _models_ready():
        pytest.skip("model files missing; run `faceguard setup`")
    front = FaceFrontEnd()
    yield front
    front.close()


def _run(stage: FaceFrontEnd, image: np.ndarray):
    return stage.run(Context(frame=Frame(image=image)))


def test_a_frame_without_a_face_stops_the_run(stage: FaceFrontEnd) -> None:
    noise = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    output = _run(stage, noise)
    assert output.stop == "no_face"
    assert output.result is None


@pytest.mark.parametrize(
    "image",
    [np.zeros((10, 10), np.uint8), np.zeros((9, 9, 3), np.float32), np.zeros((9, 9, 4), np.uint8)],
    ids=["gray", "float", "four channels"],
)
def test_wrong_image_format_is_an_error(stage: FaceFrontEnd, image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="BGR uint8"):
        _run(stage, image)


needs_frame = pytest.mark.skipif(not REAL_FRAME.exists(), reason="recorded frame not available")


@needs_frame
def test_real_frame_box_equals_the_legacy_box(stage: FaceFrontEnd) -> None:
    import cv2

    output = _run(stage, cv2.imread(str(REAL_FRAME)))
    result = output.result
    assert output.stop is None
    assert isinstance(result, FrontEndResult)
    assert result.box.as_xywh() == LEGACY_BOX
    assert 0.9 < result.box.score <= 1.0


@needs_frame
def test_real_frame_landmarks_are_in_order_and_inside_the_box(stage: FaceFrontEnd) -> None:
    import cv2

    result = _run(stage, cv2.imread(str(REAL_FRAME))).result
    pts = result.landmarks
    assert pts.shape == (5, 2) and result.mesh.shape == (478, 3)
    assert pts[0, 0] < pts[1, 0]  # eyes: image-left first
    assert pts[3, 0] < pts[4, 0]  # mouth corners: image-left first
    assert pts[2, 1] > pts[:2, 1].max() - 1  # nose below the eyes
    assert result.box.x <= pts[:, 0].mean() <= result.box.x + result.box.width
    assert result.aligned.shape == (112, 112, 3) and result.aligned.dtype == np.uint8
    assert result.alignment.rms_error < 5
    assert abs(result.alignment.rotation_deg) < 20


@needs_frame
def test_alignment_can_be_switched_off_and_resized() -> None:
    pytest.importorskip("mediapipe")
    if not _models_ready():
        pytest.skip("model files missing; run `faceguard setup`")
    import cv2

    image = cv2.imread(str(REAL_FRAME))
    off = FaceFrontEnd(align=False)
    big = FaceFrontEnd(align_size=224)
    try:
        r_off = _run(off, image).result
        assert r_off.landmarks is not None and r_off.aligned is None and r_off.alignment is None
        assert _run(big, image).result.aligned.shape == (224, 224, 3)
    finally:
        off.close()
        big.close()


def _two_faces(big_first: bool = True) -> np.ndarray:
    """The recorded face twice, side by side: once at full size, once at 60 %."""
    import cv2

    big = cv2.imread(str(REAL_FRAME))[100:380, 200:480]  # the face with some margin, 280 x 280
    small = cv2.resize(big, None, fx=0.6, fy=0.6)
    padding = np.zeros((big.shape[0] - small.shape[0], small.shape[1], 3), dtype=np.uint8)
    small = np.vstack([small, padding])
    return np.hstack([big, small] if big_first else [small, big])


@needs_frame
@pytest.mark.parametrize("big_first", [True, False], ids=["big on left", "big on right"])
def test_with_two_faces_the_best_scoring_box_keeps_its_own_landmarks(
    stage: FaceFrontEnd, big_first: bool
) -> None:
    canvas = _two_faces(big_first)
    result = _run(stage, canvas).result
    assert result.faces_detected == 2
    # The legacy rule: of all detections take the highest score (not necessarily the biggest face).
    rgb = stage._mp.Image(
        image_format=stage._mp.ImageFormat.SRGB, data=np.ascontiguousarray(canvas[:, :, ::-1])
    )
    scores = [d.categories[0].score for d in stage._detector.detect(rgb).detections]
    assert result.box.score == pytest.approx(max(scores))
    assert result.landmarks is not None
    assert result.box.x <= result.landmarks[:, 0].mean() <= result.box.x + result.box.width
    assert result.box.y <= result.landmarks[:, 1].mean() <= result.box.y + result.box.height


@needs_frame
def test_landmarks_follow_the_box_even_when_the_landmarker_lists_faces_in_another_order(
    stage: FaceFrontEnd, monkeypatch: pytest.MonkeyPatch
) -> None:
    canvas = _two_faces()
    expected = _run(stage, canvas).result

    class Reversed:
        """The real landmarker, but its list of faces comes back in the opposite order."""

        def __init__(self, real) -> None:
            self._real = real

        def detect(self, image):
            found = self._real.detect(image)
            return SimpleNamespace(face_landmarks=list(reversed(found.face_landmarks)))

    monkeypatch.setattr(stage, "_landmarker", Reversed(stage._landmarker))
    flipped = _run(stage, canvas).result
    assert expected.faces_detected == flipped.faces_detected == 2
    assert np.allclose(flipped.landmarks, expected.landmarks)


@needs_frame
def test_it_runs_inside_a_pipeline_built_from_the_registry() -> None:
    pytest.importorskip("mediapipe")
    if not _models_ready():
        pytest.skip("model files missing; run `faceguard setup`")
    import cv2

    front = REGISTRY.build("frontend", "frontend", {"max_faces": 2})
    try:
        ctx = Pipeline([front]).run(Frame(image=cv2.imread(str(REAL_FRAME))))
    finally:
        front.close()
    assert ctx.stop is None
    assert ctx.results["frontend"].box.as_xywh() == LEGACY_BOX
    assert ctx.timings_ms["frontend"] > 0
