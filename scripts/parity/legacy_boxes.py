"""Record the face boxes the legacy detector produced, for the front-end parity check.

Run this with the OLD environment (mediapipe 0.10.x, which still has `mp.solutions`):

    python scripts/parity/legacy_boxes.py <frames_dir> <out.json>

It repeats what `liveness/liveness_detector.py::detect_face` does, step by step, and stores the
box as [x, y, w, h] in pixels (or null when nothing was found) with the detector score.
`frontend_parity.py` then compares the new front-end against this file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def main(frames_dir: Path, out_path: Path) -> None:
    detector = mp.solutions.face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=0.5
    )
    boxes: dict[str, dict] = {}
    for path in sorted(p for p in frames_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        found = detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        entry: dict = {"size": [width, height], "box": None, "score": None}
        if found.detections:
            best = max(found.detections, key=lambda d: d.score[0])
            rel = best.location_data.relative_bounding_box
            entry["box"] = [
                max(0, int(rel.xmin * width)),
                max(0, int(rel.ymin * height)),
                int(rel.width * width),
                int(rel.height * height),
            ]
            entry["score"] = float(best.score[0])
        boxes[path.relative_to(frames_dir).as_posix()] = entry
    out_path.write_text(json.dumps({"mediapipe": mp.__version__, "frames": boxes}, indent=1))
    hits = sum(e["box"] is not None for e in boxes.values())
    print(f"{hits}/{len(boxes)} frames with a face, mediapipe {mp.__version__} -> {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
