"""Five-point face alignment (pure numpy).

A face recognizer expects every face in the same pose: eyes, nose and mouth at fixed pixel positions
in a 112 x 112 image. This module takes five landmarks found in a camera frame, computes the
rotation, scale and shift that move them onto the ArcFace template, and warps the frame with it.

Conventions
-----------
* Points are ``(x, y)`` pixel coordinates; the centre of the top-left pixel is ``(0, 0)``.
* The five points are always in this order, as seen in the image (not the person's left and right):
  left eye, right eye, nose tip, left mouth corner, right mouth corner.
* The transform is a *similarity*: rotation, uniform scale, translation. It never flips the face and
  never stretches it, so the shape of the face is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ArcFace / InsightFace reference positions inside a 112 x 112 crop.
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float64,
)
TEMPLATE_SIZE = 112

# Indices into the 478-point MediaPipe face mesh (the last 10 points are the two irises).
MESH_LEFT_IRIS = 468  # centre of the iris on the left side of the image
MESH_RIGHT_IRIS = 473
MESH_NOSE_TIP = 1
MESH_LEFT_MOUTH = 61
MESH_RIGHT_MOUTH = 291
MESH_POINTS_WITH_IRIS = 478
_MESH_INDICES = (
    MESH_LEFT_IRIS,
    MESH_RIGHT_IRIS,
    MESH_NOSE_TIP,
    MESH_LEFT_MOUTH,
    MESH_RIGHT_MOUTH,
)


@dataclass(frozen=True, slots=True)
class Alignment:
    """The transform from frame pixels to crop pixels, plus how well the points fit it."""

    matrix: np.ndarray  # 2 x 3, maps (x, y, 1) in the frame to the crop
    scale: float  # crop pixels per frame pixel
    rotation_deg: float  # turn applied; 0 = face already upright, + = clockwise on screen
    rms_error: float  # root-mean-square distance (crop pixels) between mapped points and template


def _template(size: int) -> np.ndarray:
    return ARCFACE_TEMPLATE * (size / TEMPLATE_SIZE)


def _check_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape != (5, 2):
        raise ValueError(f"expected 5 landmarks of shape (5, 2), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("landmarks contain NaN or infinity")
    return pts


def estimate_alignment(landmarks: np.ndarray, size: int = TEMPLATE_SIZE) -> Alignment:
    """Least-squares similarity transform that maps ``landmarks`` onto the ArcFace template.

    This is the Umeyama (1991) closed form: centre both point sets, take the SVD of their
    cross-covariance, and read rotation and scale from it. The sign fix on the last singular
    direction guarantees a proper rotation, so a mirrored fit is never returned.
    """
    src = _check_points(landmarks)
    dst = _template(size)

    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - mu_src, dst - mu_dst
    var_src = float((src_c**2).sum() / len(src))
    if var_src < 1e-12:
        raise ValueError("landmarks are all at the same position")

    cov = dst_c.T @ src_c / len(src)
    u, sv, vt = np.linalg.svd(cov)
    if sv[1] < 1e-9 * sv[0]:
        raise ValueError("landmarks lie on one line")
    flip = np.array([1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    rot = u @ np.diag(flip) @ vt
    scale = float((sv * flip).sum() / var_src)
    shift = mu_dst - scale * rot @ mu_src
    matrix = np.hstack([scale * rot, shift[:, None]])

    mapped = src @ matrix[:, :2].T + matrix[:, 2]
    rms = float(np.sqrt(((mapped - dst) ** 2).sum(axis=1).mean()))
    rotation = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
    return Alignment(matrix=matrix, scale=scale, rotation_deg=rotation, rms_error=rms)


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 2 x 3 affine matrix to an ``(n, 2)`` array of points."""
    pts = np.asarray(points, dtype=np.float64)
    return pts @ matrix[:, :2].T + matrix[:, 2]


def warp(image: np.ndarray, matrix: np.ndarray, size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Resample ``image`` into a ``size`` x ``size`` crop using a frame-to-crop ``matrix``.

    Works backwards: for every crop pixel it finds the frame position it came from and blends the
    four neighbouring frame pixels (bilinear). Positions outside the frame become black.
    Accepts ``(H, W)`` or ``(H, W, C)`` images and returns the same dtype.
    """
    if image.ndim not in (2, 3):
        raise ValueError(f"expected an (H, W) or (H, W, C) image, got shape {image.shape}")
    height, width = image.shape[:2]

    lin_inv = np.linalg.inv(matrix[:, :2])
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    out_xy = np.stack([xs.ravel(), ys.ravel()], axis=1)
    sx, sy = ((out_xy - matrix[:, 2]) @ lin_inv.T).T

    x0 = np.floor(sx).astype(np.intp)
    y0 = np.floor(sy).astype(np.intp)
    fx, fy = sx - x0, sy - y0

    flat = image.reshape(height, width, -1)  # only the sampled pixels are converted to float
    result = np.zeros((size * size, flat.shape[2]), dtype=np.float32)
    for dy, dx, weight in (
        (0, 0, (1 - fx) * (1 - fy)),
        (0, 1, fx * (1 - fy)),
        (1, 0, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        xi, yi = x0 + dx, y0 + dy
        inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
        pixels = flat[yi[inside], xi[inside]].astype(np.float32)
        result[inside] += weight[inside, None].astype(np.float32) * pixels

    result = result.reshape(size, size, -1)
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        result = np.clip(np.rint(result), info.min, info.max)
    result = result.astype(image.dtype)
    return result[:, :, 0] if image.ndim == 2 else result


def align_face(
    image: np.ndarray, landmarks: np.ndarray, size: int = TEMPLATE_SIZE
) -> tuple[np.ndarray, Alignment]:
    """Return the aligned ``size`` x ``size`` face crop and the transform that produced it."""
    alignment = estimate_alignment(landmarks, size)
    return warp(image, alignment.matrix, size), alignment


def landmarks_from_mesh(mesh: np.ndarray, width: int, height: int) -> np.ndarray:
    """Pick the five alignment points out of a MediaPipe face mesh.

    ``mesh`` holds the 478 landmarks of one face as normalised ``(x, y[, z])`` values, as the
    Tasks FaceLandmarker returns them. The result is ``(5, 2)`` in pixel coordinates.
    The model must run with iris landmarks, which is the case for ``face_landmarker.task``.
    """
    pts = np.asarray(mesh, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"expected a (478, 2 or 3) mesh, got shape {pts.shape}")
    if pts.shape[0] != MESH_POINTS_WITH_IRIS:
        raise ValueError(
            f"expected {MESH_POINTS_WITH_IRIS} mesh points (468 face + 10 iris), got {pts.shape[0]}"
        )
    return pts[list(_MESH_INDICES), :2] * np.array([width, height], dtype=np.float64)
