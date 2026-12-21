"""Record webcam frames for the red-team experiments (replaces the old web capture page).

Frames are saved exactly as the check-in page sent them: 640 x 480 JPEG at quality 95, one file
per frame, named ``0000.jpg``, ``0001.jpg``..., in ``<out>/<person>/<session>/`` together with
``meta.csv`` (frame index, time in ms since the start, bytes) so the sequence timing is kept.
"""

from __future__ import annotations

import csv
import re
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
FRAME_SIZE = (640, 480)
JPEG_QUALITY = 95


class CaptureError(ValueError):
    """Bad name, bad number, or no camera."""


def check_names(person: str, session: str) -> None:
    for label, value in (("person", person), ("session", session)):
        if not SAFE_NAME.match(value):
            raise CaptureError(f"{label} may use letters, digits, '-' and '_' only (1 to 64)")


def save_frames(
    frames: Iterable[tuple[float, np.ndarray]],
    out_dir: Path,
    person: str,
    session: str,
) -> Path:
    """Write ``(t_ms, BGR frame)`` pairs; returns the session folder. Refuses a non-empty folder."""
    import cv2

    check_names(person, session)
    folder = Path(out_dir) / person / session
    if folder.exists() and any(folder.iterdir()):
        raise CaptureError(f"{folder} already has files; pick a new session name")
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "meta.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "client_ms", "bytes"])
        for index, (t_ms, frame) in enumerate(frames):
            if frame.shape[1::-1] != FRAME_SIZE:
                frame = cv2.resize(frame, FRAME_SIZE)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise CaptureError(f"could not encode frame {index}")
            (folder / f"{index:04d}.jpg").write_bytes(buf.tobytes())
            writer.writerow([index, round(t_ms, 1), len(buf)])
    return folder


def camera_frames(
    count: int,
    fps: float,
    camera: int = 0,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    opener: Callable[[int], object] | None = None,
) -> Iterable[tuple[float, np.ndarray]]:
    """Yield ``count`` frames from a camera at about ``fps`` frames per second."""
    import cv2

    if count < 1 or not 0.1 <= fps <= 30:
        raise CaptureError("count must be at least 1 and fps between 0.1 and 30")
    cap = (opener or cv2.VideoCapture)(camera)
    if not cap.isOpened():  # type: ignore[attr-defined]
        raise CaptureError(f"cannot open camera {camera}")
    try:
        start = clock()
        for index in range(count):
            due = start + index / fps
            sleep(max(0.0, due - clock()))
            ok, frame = cap.read()  # type: ignore[attr-defined]
            if not ok:
                raise CaptureError(f"camera stopped after {index} frames")
            yield (clock() - start) * 1000.0, frame
    finally:
        cap.release()  # type: ignore[attr-defined]
