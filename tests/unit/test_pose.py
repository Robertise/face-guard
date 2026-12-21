"""Head pose: recovered angles on synthetic faces, conventions, bins, and the stage."""

from __future__ import annotations

import numpy as np
import pytest

from faceguard.core import Context, Frame
from faceguard.pose import (
    POSE_BINS,
    PoseError,
    PoseThresholds,
    classify_pose,
    estimate_pose,
    instruction_for,
    rotation_from_angles,
)
from faceguard.pose.estimate import angles_from_rotation, camera_matrix
from faceguard.pose.model3d import MESH_INDICES, MODEL_POINTS
from faceguard.stages.frontend import FrontEndResult
from faceguard.stages.headpose import HeadPoseStage, build_headpose

W, H = 640, 480


def project_mesh(
    yaw: float, pitch: float, roll: float, distance: float = 55.0, noise_px: float = 0.0, seed=0
) -> np.ndarray:
    """A fake 478-point mesh: the 3D model rotated, shifted and projected, as normalised x, y."""
    rotation = rotation_from_angles(yaw, pitch, roll)
    points = MODEL_POINTS @ rotation.T + np.array([0.0, 0.0, distance])
    camera = camera_matrix(W, H)
    uvw = points @ camera.T
    pixels = uvw[:, :2] / uvw[:, 2:3]
    if noise_px:
        pixels = pixels + np.random.default_rng(seed).normal(0, noise_px, pixels.shape)
    mesh = np.zeros((478, 3))
    mesh[list(MESH_INDICES), 0] = pixels[:, 0] / W
    mesh[list(MESH_INDICES), 1] = pixels[:, 1] / H
    return mesh


# ── The 3D model and the angle conventions ─────────────────────────────────────────────────


def test_model_has_22_distinct_points_in_camera_convention():
    assert MODEL_POINTS.shape == (22, 3)
    assert len(set(MESH_INDICES)) == 22
    nose = MODEL_POINTS[MESH_INDICES.index(1)]
    chin = MODEL_POINTS[MESH_INDICES.index(152)]
    forehead = MODEL_POINTS[MESH_INDICES.index(10)]
    assert chin[1] > nose[1] > forehead[1]  # y points down
    assert nose[2] < MODEL_POINTS[MESH_INDICES.index(234)][2]  # nose is nearer the camera
    right_eye, left_eye = MESH_INDICES.index(33), MESH_INDICES.index(263)
    assert MODEL_POINTS[right_eye][0] < 0 < MODEL_POINTS[left_eye][0]


def test_conventions_yaw_left_moves_the_nose_to_the_image_right():
    towards = np.array([0.0, 0.0, -1.0])  # where a face points
    assert (rotation_from_angles(30, 0, 0) @ towards)[0] > 0.4  # person's left = image right
    assert (rotation_from_angles(-30, 0, 0) @ towards)[0] < -0.4
    assert (rotation_from_angles(0, 30, 0) @ towards)[1] < -0.4  # looking up = nose up in image
    assert (rotation_from_angles(0, -30, 0) @ towards)[1] > 0.4
    x_axis = np.array([1.0, 0.0, 0.0])
    assert (rotation_from_angles(0, 0, 20) @ x_axis)[1] > 0.3  # clockwise: right side goes down


def test_angle_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(200):
        yaw, pitch, roll = rng.uniform(-70, 70), rng.uniform(-50, 50), rng.uniform(-40, 40)
        got = angles_from_rotation(rotation_from_angles(yaw, pitch, roll))
        assert got == pytest.approx((yaw, pitch, roll), abs=1e-6)


# ── Estimation ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("yaw", "pitch", "roll"),
    [(0, 0, 0), (30, 0, 0), (-45, 0, 0), (0, 25, 0), (0, -25, 0), (0, 0, 20), (-20, 15, -10)],
)
def test_exact_projection_is_recovered(yaw, pitch, roll):
    pose = estimate_pose(project_mesh(yaw, pitch, roll), W, H)
    assert (pose.yaw, pose.pitch, pose.roll) == pytest.approx((yaw, pitch, roll), abs=0.3)
    assert pose.error_px < 0.05
    assert pose.translation[2] == pytest.approx(55.0, rel=0.01)


def test_noise_of_one_pixel_moves_the_angles_only_a_little():
    errors = []
    for seed in range(20):
        pose = estimate_pose(project_mesh(25, -10, 5, noise_px=1.0, seed=seed), W, H)
        errors.append([pose.yaw - 25, pose.pitch + 10, pose.roll - 5])
    errors = np.abs(np.array(errors))
    assert errors.mean() < 2.0
    assert errors.max() < 6.0


def test_a_wrong_focal_length_changes_angles_by_a_few_degrees_not_wildly():
    mesh = project_mesh(30, 10, 0)
    narrow = estimate_pose(mesh, W, H, focal_scale=0.8)
    wide = estimate_pose(mesh, W, H, focal_scale=1.25)
    assert abs(narrow.yaw - 30) < 8 and abs(wide.yaw - 30) < 8


def test_smaller_face_further_away_gives_the_same_angles():
    near = estimate_pose(project_mesh(20, 5, 0, distance=40.0), W, H)
    far = estimate_pose(project_mesh(20, 5, 0, distance=90.0), W, H)
    assert near.yaw == pytest.approx(far.yaw, abs=0.5)
    assert far.translation[2] > near.translation[2]


def test_garbage_points_give_a_large_error():
    rng = np.random.default_rng(3)
    mesh = np.zeros((478, 3))
    mesh[list(MESH_INDICES), :2] = rng.uniform(0.2, 0.8, (22, 2))
    assert estimate_pose(mesh, W, H).error_px > 12.0


@pytest.mark.parametrize(
    "mesh",
    [np.zeros((100, 3)), np.zeros(478), np.full((478, 3), np.nan), np.zeros((478, 1))],
)
def test_bad_meshes_raise_pose_error(mesh):
    with pytest.raises(PoseError):
        estimate_pose(mesh, W, H)


def test_bad_image_size_raises():
    with pytest.raises(PoseError):
        estimate_pose(project_mesh(0, 0, 0), 0, H)


# ── Which pose is it? ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("yaw", "pitch", "roll", "expected"),
    [
        (0, 0, 0, "front"),
        (19, 14, 0, "front"),
        (21, 0, 0, "left"),
        (-21, 0, 0, "right"),
        (0, 16, 0, "up"),
        (0, -16, 0, "down"),
        (40, 10, 0, "left"),
        (10, 40, 0, "up"),  # the larger excess wins
        (0, 0, 31, None),  # tilted sideways
        (-30, -30, 35, None),
    ],
)
def test_classify_pose(yaw, pitch, roll, expected):
    assert classify_pose(yaw, pitch, roll) == expected


def test_classify_between_views_is_none():
    custom = PoseThresholds(front_yaw=10, front_pitch=10, turn=25, tilt=25)
    assert classify_pose(15, 0, 0, custom) is None
    assert classify_pose(25, 0, 0, custom) == "left"


def test_every_bin_has_an_instruction():
    assert set(POSE_BINS) == {"front", "left", "right", "up", "down"}
    for pose_bin in POSE_BINS:
        assert instruction_for(pose_bin)
    with pytest.raises(ValueError, match="unknown pose"):
        instruction_for("sideways")


# ── The stage ──────────────────────────────────────────────────────────────────────────────


def make_ctx(mesh: np.ndarray | None) -> Context:
    from faceguard.stages.frontend import FaceBox

    front = FrontEndResult(box=FaceBox(0, 0, 10, 10, 0.9), faces_detected=1, mesh=mesh)
    image = np.zeros((H, W, 3), dtype=np.uint8)
    return Context(frame=Frame(image=image), results={"frontend": front})


def test_stage_reports_pose_and_bin():
    out = HeadPoseStage().run(make_ctx(project_mesh(0, 0, 0)))
    assert out.stop is None
    assert out.result.frontal and out.result.pose_bin == "front"
    out = HeadPoseStage().run(make_ctx(project_mesh(30, 0, 0)))
    assert out.result.pose_bin == "left" and not out.result.frontal


def test_stage_stops_on_extreme_pose():
    out = HeadPoseStage(max_yaw=40).run(make_ctx(project_mesh(55, 0, 0)))
    assert out.stop == "extreme_pose"
    assert out.result.pose.yaw == pytest.approx(55, abs=0.5)


def test_stage_stops_on_unreliable_landmarks():
    rng = np.random.default_rng(3)
    mesh = np.zeros((478, 3))
    mesh[list(MESH_INDICES), :2] = rng.uniform(0.2, 0.8, (22, 2))
    assert HeadPoseStage().run(make_ctx(mesh)).stop == "pose_unreliable"


def test_stage_stops_without_a_mesh_and_needs_the_frontend():
    assert HeadPoseStage().run(make_ctx(None)).stop == "no_landmarks"
    empty = Context(frame=Frame(image=np.zeros((H, W, 3), dtype=np.uint8)))
    with pytest.raises(RuntimeError, match="frontend"):
        HeadPoseStage().run(empty)


def test_stage_rejects_bad_limits():
    for kwargs in ({"max_yaw": 0}, {"max_pitch": -1}, {"max_error_px": 0}, {"focal_scale": 0}):
        with pytest.raises(ValueError):
            HeadPoseStage(**kwargs)


def test_stage_is_registered_and_takes_thresholds_from_config():
    import faceguard.stages  # noqa: F401  (registers the stage types)
    from faceguard.core import REGISTRY

    stage = REGISTRY.build("headpose", "pose", {"thresholds": {"turn": 30}, "max_yaw": 60})
    assert stage.thresholds.turn == 30 and stage.max_yaw == 60
    assert isinstance(build_headpose("x", {}), HeadPoseStage)
