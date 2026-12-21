"""Compare our PnP head pose with the pose MediaPipe's landmarker reports (temporary check).

MediaPipe's face landmarker can return a 4 x 4 "facial transformation matrix" that fits its own
canonical model to the mesh in 3D. It is an independent estimate (it uses the depth the network
predicts, we use only the 2D points), so agreement is a real-data check of our conventions and
of the 22-point model. It is not ground truth.

    PYTHONPATH=src python scripts/parity/pose_vs_mediapipe.py FRAMES_DIR [--limit N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from faceguard import assets
from faceguard.pose import estimate_pose
from faceguard.pose.estimate import angles_from_rotation


def main() -> None:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    paths = sorted(p for p in args.frames.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if args.limit:
        paths = paths[:: max(1, len(paths) // args.limit)]
    landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(assets.require("face_landmarker.task"))),
            num_faces=1,
            output_facial_transformation_matrixes=True,
            running_mode=vision.RunningMode.IMAGE,
        )
    )
    flip = np.diag([1.0, -1.0, -1.0])  # OpenGL-style (y up, z to the viewer) -> OpenCV style
    rows = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        height, width = image.shape[:2]
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image[:, :, ::-1]))
        result = landmarker.detect(rgb)
        if not result.face_landmarks:
            continue
        mesh = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]])
        ours = estimate_pose(mesh, width, height)
        matrix = np.array(result.facial_transformation_matrixes[0])[:3, :3]
        matrix = matrix / np.linalg.norm(matrix, axis=0)
        theirs = angles_from_rotation(flip @ matrix @ flip)
        rows.append([ours.yaw, ours.pitch, ours.roll, *theirs, ours.error_px])
    data = np.array(rows)
    diff = data[:, :3] - data[:, 3:6]
    print(f"frames with a face: {len(data)} of {len(paths)}")
    print(f"ours yaw range {data[:, 0].min():.0f}..{data[:, 0].max():.0f}, "
          f"pitch {data[:, 1].min():.0f}..{data[:, 1].max():.0f}")
    for i, name in enumerate(("yaw", "pitch", "roll")):
        corr = np.corrcoef(data[:, i], data[:, 3 + i])[0, 1]
        print(f"{name:5s} mean diff {diff[:, i].mean():+5.1f}  mean |diff| {np.abs(diff[:, i]).mean():4.1f}"
              f"  p95 |diff| {np.percentile(np.abs(diff[:, i]), 95):4.1f}  corr {corr:.3f}")
    print(f"reprojection error px: mean {data[:, 6].mean():.2f}  max {data[:, 6].max():.2f}")


if __name__ == "__main__":
    main()
