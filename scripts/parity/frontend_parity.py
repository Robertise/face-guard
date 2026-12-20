"""Check that the new front-end finds the same face boxes as the legacy detector.

Step 1, in the OLD environment:   python scripts/parity/legacy_boxes.py <frames_dir> legacy.json
Step 2, in the NEW environment:   python scripts/parity/frontend_parity.py <frames_dir> legacy.json

The liveness crop is calibrated to the legacy box, so the new box must match it. The script also
reports how often landmarks were found, whether the eyes and mouth corners come out in the order
the alignment expects, and how well the five points fit the ArcFace template.
Exit code 0 when every frame passes, 1 otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from faceguard.core import Context, Frame
from faceguard.stages.frontend import FaceFrontEnd

# A box counts as matching when every number is within this many pixels of the legacy one.
BOX_TOLERANCE_PX = 2


def main(frames_dir: Path, legacy_path: Path) -> int:
    legacy = json.loads(legacy_path.read_text())
    stage = FaceFrontEnd()
    box_diffs, rms, rotations = [], [], []
    no_face, no_landmarks, bad_order = [], [], []
    for rel, entry in legacy["frames"].items():
        image = cv2.imread(str(frames_dir / rel))
        output = stage.run(Context(frame=Frame(image=image)))
        if output.result is None:
            if entry["box"] is not None:
                no_face.append(rel)
            continue
        if entry["box"] is None:
            no_face.append(rel)  # new finds a face the legacy code did not
            continue
        result = output.result
        box_diffs.append(np.abs(np.array(result.box.as_xywh()) - np.array(entry["box"])))
        if result.landmarks is None:
            no_landmarks.append(rel)
            continue
        pts = result.landmarks
        if not (pts[0, 0] < pts[1, 0] and pts[3, 0] < pts[4, 0] and pts[2, 1] > pts[:2, 1].min()):
            bad_order.append(rel)
        rms.append(result.alignment.rms_error)
        rotations.append(result.alignment.rotation_deg)
    stage.close()

    total = len(legacy["frames"])
    diffs = np.array(box_diffs)
    over = int((diffs.max(axis=1) > BOX_TOLERANCE_PX).sum()) if len(diffs) else 0
    print(f"legacy mediapipe {legacy['mediapipe']}, frames {total}")
    print(f"face found differently from legacy: {len(no_face)}")
    print(f"boxes compared: {len(diffs)}; max |diff| x,y,w,h = {diffs.max(axis=0).tolist()}")
    print(f"boxes off by more than {BOX_TOLERANCE_PX} px: {over}")
    print(f"landmarks missing (detector found the face): {len(no_landmarks)}")
    for rel in no_landmarks:
        print(f"    {rel}")
    print(f"landmarks in the wrong order: {len(bad_order)}")
    print(f"fit residual px: median {np.median(rms):.2f}, max {np.max(rms):.2f}")
    print(f"roll applied deg: min {np.min(rotations):.1f}, max {np.max(rotations):.1f}")
    return 0 if not (no_face or over or bad_order) else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
