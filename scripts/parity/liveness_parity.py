"""Check that the new liveness pieces behave exactly like the legacy ones.

Run it from the repository root in the OLD environment (the one that has torch and the legacy
`liveness/` package), with the new package on the path:

    PYTHONPATH=src python scripts/parity/liveness_parity.py <frames_dir> <legacy_boxes.json>

`legacy_boxes.json` comes from `legacy_boxes.py`. Four comparisons:

1. crop        legacy `crop_face` against `faceguard.liveness.crop_face` on every recorded frame;
2. preprocess  legacy `prepare_face` tensor against `faceguard.liveness.preprocess`;
3. gate        `face_size_status` on random boxes;
4. smoother    legacy `LivenessSmoother` against the new one on random frame streams,
               including frames without a face, jumps and gaps.

Exit code 0 when everything matches exactly.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from liveness.fas_common import crop_face as legacy_crop
from liveness.fas_common import prepare_face as legacy_prepare
from liveness.gates import face_size_status as legacy_gate
from liveness.temporal import LivenessSmoother as LegacySmoother

from faceguard.liveness import LivenessSmoother, crop_face, face_size_status, preprocess
from faceguard.liveness.crop import CropSettings

CONFIG_PATH = Path("checkpoints/liveness_config.json")


def check_frames(frames_dir: Path, boxes: dict, crop_cfg: dict) -> tuple[int, int, float]:
    settings = CropSettings(**crop_cfg)
    crops = mismatched = 0
    worst = 0.0
    for rel, entry in boxes.items():
        image = cv2.imread(str(frames_dir / rel))
        old = legacy_crop(image, entry["box"], crop_cfg) if entry["box"] else None
        new = crop_face(image, entry["box"], settings) if entry["box"] else None
        if (old is None) != (new is None) or (old is not None and not np.array_equal(old, new)):
            mismatched += 1
            continue
        if old is None:
            continue
        crops += 1
        diff = np.abs(legacy_prepare(old).numpy() - preprocess(new)[0]).max()
        worst = max(worst, float(diff))
    return crops, mismatched, worst


def check_gate(rng: random.Random, n: int = 20000) -> int:
    wrong = 0
    for _ in range(n):
        box = [rng.randint(0, 600), rng.randint(0, 400), rng.randint(-5, 700), rng.randint(0, 400)]
        width = rng.choice([0, 320, 640, 1280])
        lo = rng.uniform(0.1, 0.4)
        hi = rng.uniform(lo, 0.95)
        wrong += str(legacy_gate(box, width, lo, hi)) != str(face_size_status(box, width, lo, hi))
    return wrong


def check_smoother(rng: random.Random, streams: int = 500, length: int = 120) -> int:
    wrong = 0
    for _ in range(streams):
        kwargs = {
            "window_s": rng.uniform(0.5, 2.0),
            "t_on": (t_on := rng.uniform(0.1, 0.6)),
            "t_off": rng.uniform(0.01, t_on),
            "min_frames": rng.randint(1, 5),
            "reset_s": rng.uniform(0.3, 1.5),
            "jump_ratio": rng.uniform(0.2, 1.0),
        }
        old, new = LegacySmoother(**kwargs), LivenessSmoother(**kwargs)
        t, box = 0.0, [200, 150, 160, 160]
        for _ in range(length):
            t += rng.choice([0.05, 0.1, 0.2, 0.5, 1.8])
            if rng.random() < 0.15:
                p, b = None, None
            else:
                p = rng.random() ** rng.choice([1, 3])
                if rng.random() < 0.1:
                    box = [rng.randint(0, 480), rng.randint(0, 300), 160, 160]
                b = box
            a, b2 = old.update(t, p, b), new.update(t, p, b)
            if a[0] != str(b2[0]) or a[1] != b2[1]:
                wrong += 1
                break
    return wrong


def main(frames_dir: Path, legacy_path: Path) -> int:
    config = json.loads(CONFIG_PATH.read_text())
    boxes = json.loads(legacy_path.read_text())["frames"]
    rng = random.Random(0)

    crops, mismatched, worst = check_frames(frames_dir, boxes, config["crop"])
    print(f"crop: {crops} frames compared, {mismatched} differ")
    print(f"preprocess: largest difference to the legacy tensor {worst:.2e}")
    gate_wrong = check_gate(rng)
    print(f"gate: 20000 random boxes, {gate_wrong} differ")
    smoother_wrong = check_smoother(rng)
    print(f"smoother: 500 random streams, {smoother_wrong} differ")
    return 0 if not (mismatched or worst > 1e-6 or gate_wrong or smoother_wrong) else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
