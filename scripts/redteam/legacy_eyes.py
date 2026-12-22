"""Cache the coursework FaceMesh eye centres so the moved red-team code can reproduce old runs.

The recorded red-team runs placed glasses and masks with the old ``mediapipe.solutions`` FaceMesh.
MediaPipe 0.10.30 and later no longer ship it, and the Tasks landmarker that replaces it puts the
eye corners 1.8 px away on median (5.5 px at the 95th percentile). This script runs the old model
once and writes ``data/redteam/eyes_legacy.json``; ``faceguard.redteam.target.faces.EyeLandmarks``
reads it and answers from it for every image it covers.

Covered images: every frame and gallery photo found under the given folders, and the same image
after a JPEG round trip at quality 95 (what every evaluation feeds the system). Frames with a
rendered attack are not covered; they use the Tasks landmarker.

Run it with Python <= 3.12 and the old pins (the coursework environment works):

    pip install "mediapipe==0.10.21" "numpy<2" opencv-python-headless
    python scripts/redteam/legacy_eyes.py data/redteam/frames data/redteam/gallery \
        data/redteam/gallery_people data/redteam/gallery_demo

It imports nothing from this repository, so it runs in that old environment as it is.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

LEFT_EYE = (33, 133)
RIGHT_EYE = (362, 263)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_key(img: np.ndarray) -> str:
    """Same key as faceguard.redteam.target.faces.image_key."""
    h = hashlib.sha1(str(img.shape).encode())
    h.update(np.ascontiguousarray(img).tobytes())
    return h.hexdigest()


def jpeg(img: np.ndarray, q: int) -> np.ndarray:
    return cv2.imdecode(
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/redteam/eyes_legacy.json"))
    ap.add_argument("--jpeg-quality", type=int, nargs="*", default=[95])
    args = ap.parse_args()

    import mediapipe as mp

    if not hasattr(mp, "solutions"):
        raise SystemExit(f"mediapipe {mp.__version__} has no FaceMesh solution; install 0.10.21")
    mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
    )

    def eyes(img: np.ndarray):
        h, w = img.shape[:2]
        res = mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        return [
            np.mean([[lm[i].x * w, lm[i].y * h] for i in ids], axis=0).tolist()
            for ids in (LEFT_EYE, RIGHT_EYE)
        ]

    cache: dict = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    files = sorted(p for d in args.folders for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)
    for n, f in enumerate(files, 1):
        img = cv2.imread(str(f))
        if img is None:
            continue
        for variant in [img] + [jpeg(img, q) for q in args.jpeg_quality]:
            key = image_key(variant)
            if key not in cache:
                cache[key] = eyes(variant)
        if n % 200 == 0:
            print(f"{n}/{len(files)} images")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cache), encoding="utf-8")
    print(
        f"{len(files)} images, {len(cache)} cache entries -> {args.out} "
        f"(mediapipe {mp.__version__})"
    )


if __name__ == "__main__":
    main()
