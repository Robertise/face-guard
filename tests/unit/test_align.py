"""Tests for five-point face alignment. All data is synthetic: the right answer is known exactly."""

from __future__ import annotations

import numpy as np
import pytest

from faceguard.core import align
from faceguard.core.align import (
    ARCFACE_TEMPLATE,
    align_face,
    estimate_alignment,
    landmarks_from_mesh,
    transform_points,
    warp,
)


def _similarity(scale: float, degrees: float, shift: tuple[float, float]) -> np.ndarray:
    a = np.radians(degrees)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.hstack([scale * rot, np.array(shift)[:, None]])


def _invert(matrix: np.ndarray) -> np.ndarray:
    lin_inv = np.linalg.inv(matrix[:, :2])
    return np.hstack([lin_inv, (-lin_inv @ matrix[:, 2])[:, None]])


def _landmarks_for(frame_to_crop: np.ndarray) -> np.ndarray:
    """Frame landmarks that the given transform would carry exactly onto the template."""
    return transform_points(_invert(frame_to_crop), ARCFACE_TEMPLATE)


def test_template_points_need_no_change() -> None:
    result = estimate_alignment(ARCFACE_TEMPLATE)
    assert np.allclose(result.matrix, [[1, 0, 0], [0, 1, 0]], atol=1e-9)
    assert result.scale == pytest.approx(1.0)
    assert result.rotation_deg == pytest.approx(0.0, abs=1e-9)
    assert result.rms_error < 1e-9


@pytest.mark.parametrize("scale", [0.4, 1.0, 2.7])
@pytest.mark.parametrize("degrees", [-70.0, 0.0, 25.0, 140.0])
def test_recovers_a_known_transform(scale: float, degrees: float) -> None:
    truth = _similarity(scale, degrees, (31.5, -12.25))
    result = estimate_alignment(_landmarks_for(truth))
    assert np.allclose(result.matrix, truth, atol=1e-8)
    assert result.scale == pytest.approx(scale)
    assert result.rotation_deg == pytest.approx(degrees, abs=1e-6)
    assert result.rms_error < 1e-8


def test_mapped_landmarks_land_on_the_template_within_a_tenth_of_a_pixel() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        shift = tuple(rng.uniform(-200, 200, 2))
        truth = _similarity(rng.uniform(0.3, 3), rng.uniform(-90, 90), shift)
        points = _landmarks_for(truth)
        mapped = transform_points(estimate_alignment(points).matrix, points)
        assert np.abs(mapped - ARCFACE_TEMPLATE).max() < 0.1


def test_noisy_landmarks_give_a_small_residual_and_stay_close() -> None:
    rng = np.random.default_rng(1)
    truth = _similarity(1.6, 12.0, (-30.0, 8.0))
    points = _landmarks_for(truth) + rng.normal(0, 1.0, (5, 2))  # one pixel of landmark noise
    result = estimate_alignment(points)
    assert result.rms_error < 1.5
    assert np.abs(result.matrix - truth).max() < 0.1 * max(1.0, abs(truth).max())


def test_a_mirrored_face_is_never_flipped() -> None:
    mirrored = ARCFACE_TEMPLATE * np.array([-1.0, 1.0]) + np.array([112.0, 0.0])
    result = estimate_alignment(mirrored)
    assert np.linalg.det(result.matrix[:, :2]) > 0
    assert result.rms_error > 5  # the fit is poor, and the residual says so


@pytest.mark.parametrize("mirror", [False, True], ids=["noisy", "mirrored"])
def test_fit_is_as_good_as_a_brute_force_search_over_rotations(mirror: bool) -> None:
    rng = np.random.default_rng(3)
    points = ARCFACE_TEMPLATE * 1.3 + rng.normal(0, 2.0, (5, 2)) + np.array([40.0, -15.0])
    if mirror:
        points[:, 0] *= -1
    src_c = points - points.mean(axis=0)
    dst_c = ARCFACE_TEMPLATE - ARCFACE_TEMPLATE.mean(axis=0)
    best = np.inf
    for angle in np.radians(np.arange(0, 360, 0.05)):
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        turned = src_c @ rot.T
        scale = (dst_c * turned).sum() / (src_c**2).sum()
        best = min(best, float(((dst_c - scale * turned) ** 2).sum() / 5))
    assert estimate_alignment(points).rms_error == pytest.approx(np.sqrt(best), abs=1e-3)


def test_size_scales_the_template() -> None:
    result = estimate_alignment(ARCFACE_TEMPLATE * 2, size=224)
    assert result.scale == pytest.approx(1.0)
    assert result.rms_error < 1e-9


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 2)),
        np.zeros((5, 3)),
        np.full((5, 2), 7.0),
        np.column_stack([np.arange(5.0), 2 * np.arange(5.0)]),
        np.where(np.eye(5, 2) > 0, np.nan, 1.0),
    ],
    ids=["four points", "three columns", "all identical", "collinear", "nan"],
)
def test_rejects_unusable_landmarks(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        estimate_alignment(bad)


def test_warp_is_exact_for_a_linear_ramp() -> None:
    # Bilinear sampling reproduces a plane exactly, so any error here is a bug in the geometry.
    yy, xx = np.mgrid[0:300, 0:400].astype(np.float64)
    image = (0.2 * xx + 0.3 * yy).astype(np.float32)
    matrix = _similarity(0.8, 30.0, (20.0, 5.0))
    crop = warp(image, matrix, 112)

    lin_inv = np.linalg.inv(matrix[:, :2])
    gy, gx = np.mgrid[0:112, 0:112].astype(np.float64)
    src = (np.stack([gx.ravel(), gy.ravel()], 1) - matrix[:, 2]) @ lin_inv.T
    expected = (0.2 * src[:, 0] + 0.3 * src[:, 1]).reshape(112, 112)
    inside = (src[:, 0] >= 0) & (src[:, 0] <= 399) & (src[:, 1] >= 0) & (src[:, 1] <= 299)
    inside = inside.reshape(112, 112)
    assert inside.sum() > 5000
    assert np.abs(crop[inside] - expected[inside]).max() < 1e-3


def test_warp_pixels_outside_the_frame_are_black() -> None:
    image = np.full((50, 50, 3), 200, dtype=np.uint8)
    crop = warp(image, _similarity(1.0, 0.0, (80.0, 80.0)), 112)  # frame covers only a corner
    assert crop[0, 0].tolist() == [0, 0, 0]
    assert crop[100, 100].tolist() == [200, 200, 200]


def test_warp_keeps_dtype_and_handles_gray_and_colour() -> None:
    colour = np.random.default_rng(2).integers(0, 256, (90, 120, 3), dtype=np.uint8)
    gray = colour[:, :, 0]
    matrix = _similarity(1.0, 0.0, (0.0, 0.0))
    assert warp(colour, matrix, 64).shape == (64, 64, 3)
    assert warp(colour, matrix, 64).dtype == np.uint8
    assert warp(gray, matrix, 64).shape == (64, 64)
    # With an identity transform the crop is just the top-left corner of the frame.
    assert np.array_equal(warp(colour, matrix, 64), colour[:64, :64])
    with pytest.raises(ValueError):
        warp(np.zeros((4,)), matrix, 64)


def _blob_image(points: np.ndarray, shape: tuple[int, int], sigma: float) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    image = np.zeros(shape)
    for x, y in points:
        image += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    return image.astype(np.float32)


def _centroid(patch: np.ndarray, centre: np.ndarray, radius: int) -> np.ndarray:
    cx, cy = int(round(centre[0])), int(round(centre[1]))
    window = patch[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1].astype(np.float64)
    gy, gx = np.mgrid[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1]
    return np.array([(window * gx).sum(), (window * gy).sum()]) / window.sum()


@pytest.mark.parametrize(
    ("scale", "degrees"), [(1.0, 0.0), (0.6, 20.0), (1.4, -35.0)], ids=["same", "shrink", "enlarge"]
)
def test_aligned_crop_puts_each_landmark_on_its_template_position(
    scale: float, degrees: float
) -> None:
    # Draw a dot at each of the five landmarks, align, and find the dots again in the crop.
    truth = _similarity(scale, degrees, (0.0, 0.0))
    truth[:, 2] = ARCFACE_TEMPLATE.mean(axis=0) - truth[:, :2] @ np.array([130.0, 130.0])
    points = _landmarks_for(truth)  # a face centred in a 260 x 260 frame
    assert points.min() > 10 and points.max() < 250
    image = _blob_image(points, (260, 260), sigma=2.5 / scale)
    crop, result = align_face(image, points)
    assert result.rms_error < 1e-8
    for found, expected in zip(
        (_centroid(crop, p, 6) for p in ARCFACE_TEMPLATE), ARCFACE_TEMPLATE, strict=True
    ):
        assert np.abs(found - expected).max() < 0.1


def test_landmarks_from_mesh_picks_the_right_points_in_pixels() -> None:
    mesh = np.zeros((478, 3))
    chosen = {
        468: (0.30, 0.40),
        473: (0.70, 0.41),
        1: (0.50, 0.60),
        61: (0.35, 0.80),
        291: (0.65, 0.79),
    }
    for index, (x, y) in chosen.items():
        mesh[index] = (x, y, 0.1)
    points = landmarks_from_mesh(mesh, width=200, height=100)
    assert points.shape == (5, 2)
    assert np.allclose(points, [[60, 40], [140, 41], [100, 60], [70, 80], [130, 79]])
    assert points[0, 0] < points[1, 0]  # first eye is on the left of the image


def test_landmarks_from_mesh_needs_the_iris_points() -> None:
    with pytest.raises(ValueError, match="478"):
        landmarks_from_mesh(np.zeros((468, 3)), 100, 100)
    with pytest.raises(ValueError):
        landmarks_from_mesh(np.zeros(478), 100, 100)


def test_module_constants_are_consistent() -> None:
    assert ARCFACE_TEMPLATE.shape == (5, 2)
    assert align.TEMPLATE_SIZE == 112
    assert len(set(align._MESH_INDICES)) == 5
    assert max(align._MESH_INDICES) < align.MESH_POINTS_WITH_IRIS
