"""Head pose from the face mesh: a rotation found by solving the perspective-n-point problem.

We know the 3D positions of 22 landmarks on an average head (``model3d``) and where the landmarker
found them in the image. ``cv2.solvePnP`` finds the rotation and shift of the head that make the
model project onto those image points. The rotation is then written as three angles.

Angle conventions (all in degrees, 0 when the face looks straight at the camera):

* ``yaw``   > 0 when the person turns their head to **their own left** (the nose moves towards the
  right of the image); < 0 to their right.
* ``pitch`` > 0 when the person looks **up**; < 0 looking down.
* ``roll``  > 0 when the head tilts **clockwise** as seen in the image; < 0 anticlockwise.

The camera is unknown, so its field of view is assumed (``focal_scale`` times the longer image
side as the focal length). A wrong guess changes the angles by a few degrees at most: good enough
for "is the head turned enough for this enrolment step", not for measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from faceguard.pose.model3d import MESH_INDICES, MODEL_POINTS


class PoseError(RuntimeError):
    """The pose could not be estimated (too few points, or the solver failed)."""


@dataclass(frozen=True, slots=True)
class Pose:
    """The head's orientation and where it sits in front of the camera.

    ``rotation`` is the 3 x 3 matrix that turns the model into the head as the camera sees it.
    ``error_px`` is the mean distance between the landmarks and the model projected with the
    solved pose: a large value means the points do not fit a head (a wrong or distorted detection).
    """

    yaw: float
    pitch: float
    roll: float
    rotation: np.ndarray
    translation: np.ndarray  # (3,) centimetres; z is the distance to the camera
    error_px: float


def rotation_from_angles(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """The rotation matrix for the angle conventions above (inverse of ``angles_from_rotation``)."""
    # Rows of the camera convention: x right, y down, z away from the camera.
    a, b, c = np.radians([-yaw, -pitch, roll])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return ry @ rx @ rz


def angles_from_rotation(rotation: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees for ``rotation = Ry . Rx . Rz`` in the conventions above."""
    r = np.asarray(rotation, dtype=np.float64)
    b = np.arcsin(np.clip(-r[1, 2], -1.0, 1.0))
    a = np.arctan2(r[0, 2], r[2, 2])
    c = np.arctan2(r[1, 0], r[1, 1])
    return float(-np.degrees(a)), float(-np.degrees(b)), float(np.degrees(c))


def camera_matrix(width: int, height: int, focal_scale: float = 1.0) -> np.ndarray:
    focal = focal_scale * max(width, height)
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)


def estimate_pose(mesh: np.ndarray, width: int, height: int, *, focal_scale: float = 1.0) -> Pose:
    """Head pose from a (478, 2 or 3) mesh of normalised landmark coordinates.

    ``mesh`` is what the front-end reports: x and y between 0 and 1 across the image.
    """
    import cv2

    mesh = np.asarray(mesh, dtype=np.float64)
    if mesh.ndim != 2 or mesh.shape[1] < 2 or mesh.shape[0] <= max(MESH_INDICES):
        raise PoseError(f"expected a face mesh of at least 468 points, got shape {mesh.shape}")
    if width < 1 or height < 1:
        raise PoseError("image size must be positive")
    image_points = mesh[list(MESH_INDICES), :2] * np.array([width, height], dtype=np.float64)
    if not np.isfinite(image_points).all():
        raise PoseError("the mesh holds points that are not numbers")

    camera = camera_matrix(width, height, focal_scale)
    zero_distortion = np.zeros((4, 1))
    # EPnP gives a good start from any pose; the iterative step then minimises reprojection error.
    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS, image_points, camera, zero_distortion, flags=cv2.SOLVEPNP_EPNP
    )
    if ok:
        ok, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS,
            image_points,
            camera,
            zero_distortion,
            rvec,
            tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    if not ok:
        raise PoseError("solvePnP did not find a pose")
    rotation, _ = cv2.Rodrigues(rvec)
    projected, _ = cv2.projectPoints(MODEL_POINTS, rvec, tvec, camera, zero_distortion)
    error = float(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1).mean())
    yaw, pitch, roll = angles_from_rotation(rotation)
    return Pose(
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        rotation=rotation,
        translation=tvec.reshape(3),
        error_px=error,
    )
