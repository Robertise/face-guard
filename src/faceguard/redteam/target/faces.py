"""
faces.py – the attacked system's face path: detection, the padded box crop, the lighting enhancer,
eye landmarks for placing glasses and masks, and galleries of enrolled identities built from images.

Detection uses the MediaPipe Tasks face detector with the same BlazeFace short-range model and the
same selection rule (highest score) as the coursework; on 110 real frames its boxes are identical
to the old ``mediapipe.solutions`` ones (0 px difference, Phase 2).

Eye centres are the mean of two FaceMesh eye corners. The coursework used the old FaceMesh
graph (``mediapipe.solutions``, removed in MediaPipe 0.10.30), and the Tasks landmarker places
the corners differently (median 1.8 px, 95th percentile 5.5 px on 225 held-out frames). So
:class:`EyeLandmarks` first looks up a cache of the old model's eye centres, keyed by the image's
pixels (``eyes_legacy.json``, written by ``scripts/redteam/legacy_eyes.py`` in an environment that
still has MediaPipe 0.10.21). Images not in the cache, such as frames with a rendered attack,
use the Tasks landmarker.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from faceguard import assets
from faceguard.redteam import config
from faceguard.redteam.target.legacy import crop_face_from_bbox, enhance_inference_crop

CROP_PAD = 0.15                  # the old backend's crop_face_from_bbox default
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# FaceMesh indices of the eye corners. "Left" means the left of the image
# (the subject's right eye).
LEFT_EYE = (33, 133)
RIGHT_EYE = (362, 263)

LEGACY_EYES_FILE = "eyes_legacy.json"


def _mp_image(img_bgr: np.ndarray):
    import mediapipe as mp
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_bgr[:, :, ::-1]))


class FaceDetector:
    """BlazeFace short-range (MediaPipe Tasks), min confidence 0.5, highest-scoring face."""

    def __init__(self, model_selection: int = 0, models_dir: Optional[Path] = None):
        if model_selection != 0:
            raise ValueError("only the short-range model (model_selection=0) is available")
        from mediapipe.tasks.python import BaseOptions, vision
        path = assets.require("blaze_face_short_range.tflite", models_dir)
        self._fd = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            min_detection_confidence=0.5, running_mode=vision.RunningMode.IMAGE))

    def detect(self, img_bgr: np.ndarray) -> Optional[list[int]]:
        """[x, y, w, h] of the most confident face, or None."""
        if img_bgr is None or img_bgr.size == 0:
            return None
        detections = self._fd.detect(_mp_image(img_bgr)).detections
        if not detections:
            return None
        best = max(detections, key=lambda d: d.categories[0].score)
        r = best.bounding_box
        return [max(0, int(r.origin_x)), max(0, int(r.origin_y)), int(r.width), int(r.height)]


def crop_window(bbox: list[int], shape: tuple[int, ...], pad: float = CROP_PAD) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the region crop_face_from_bbox returns."""
    x, y, w, h = bbox
    H, W = shape[:2]
    dx, dy = int(w * pad), int(h * pad)
    return max(0, x - dx), max(0, y - dy), min(W, x + w + dx), min(H, y + h + dy)


def crop(img_bgr: np.ndarray, bbox: list[int]) -> np.ndarray:
    return crop_face_from_bbox(img_bgr, bbox)


def enhance(face_bgr: np.ndarray) -> tuple[np.ndarray, Optional[dict]]:
    """The lighting enhancer exactly as check-in applies it (bypassed in normal light)."""
    return enhance_inference_crop(face_bgr)


def image_key(img_bgr: np.ndarray) -> str:
    """Cache key of an image: SHA-1 of its shape and pixels."""
    h = hashlib.sha1(str(img_bgr.shape).encode())
    h.update(np.ascontiguousarray(img_bgr).tobytes())
    return h.hexdigest()


def load_legacy_eyes(path: Optional[Path] = None) -> dict[str, Optional[list]]:
    path = Path(path) if path else config.data_dir() / LEGACY_EYES_FILE
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


class EyeLandmarks:
    """Eye centres [[x_left, y_left], [x_right, y_right]] in pixels (still images).

    ``legacy_cache``: a dict from :func:`image_key` to the old FaceMesh result (None = no face);
    by default loaded from ``<data dir>/eyes_legacy.json`` when it exists. ``hits``/``misses``
    count how often the cache answered.
    """

    def __init__(self, legacy_cache: Optional[dict] = None, models_dir: Optional[Path] = None):
        from mediapipe.tasks.python import BaseOptions, vision
        path = assets.require("face_landmarker.task", models_dir)
        self._mesh = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)), num_faces=1,
            min_face_detection_confidence=0.5, running_mode=vision.RunningMode.IMAGE))
        self.legacy = load_legacy_eyes() if legacy_cache is None else legacy_cache
        self.hits = 0
        self.misses = 0

    def eyes(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """[[x_left, y_left], [x_right, y_right]] in pixels, or None when no face mesh is found."""
        if self.legacy:
            key = image_key(img_bgr)
            if key in self.legacy:
                self.hits += 1
                val = self.legacy[key]
                return None if val is None else np.array(val, np.float32)
        self.misses += 1
        pts = self.mesh(img_bgr)
        if pts is None:
            return None
        return eyes_from_mesh(pts)

    def mesh(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """The 468 FaceMesh points in pixels, shape (468, 2), from the Tasks landmarker (no cache)."""
        h, w = img_bgr.shape[:2]
        res = self._mesh.detect(_mp_image(img_bgr))
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0][:468]
        return np.array([[p.x * w, p.y * h] for p in lm], np.float32)


def eyes_from_mesh(mesh_px: np.ndarray) -> np.ndarray:
    """Eye centres [[x_left, y_left], [x_right, y_right]] from (468, 2) mesh points in pixels."""
    return np.array([mesh_px[list(LEFT_EYE)].mean(axis=0), mesh_px[list(RIGHT_EYE)].mean(axis=0)],
                    np.float32)


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)


@dataclass
class Gallery:
    """Enrolled embeddings per identity, as the DB would hold them (one per enrolled image)."""
    embeddings: dict[str, np.ndarray]          # id -> (n, 512), L2-normalised

    def as_db(self) -> list[dict]:
        """The list LegacyRecognizer.find_match expects."""
        return [{"employee_id": k, "name": k, "angle": str(i), "embedding": e}
                for k, embs in self.embeddings.items() for i, e in enumerate(embs)]

    def ids(self) -> list[str]:
        return sorted(self.embeddings)


GALLERY_PER_ID = 5               # Register enrols 5 angles: front, left, right, up, down


def build_gallery(root: Path, recognizer, detector: FaceDetector, max_per_id: int = GALLERY_PER_ID,
                  cache_dir: Optional[Path] = None) -> tuple[Gallery, dict]:
    """Embed every identity folder under `root` (root/<id>/*.jpg) through the backend path.

    Each identity gets `max_per_id` embeddings (5, like the DB after Register), so
    every identity is scored over the same number of images. Returns the gallery and
    a report: images used and skipped (no face) per id, and `uneven`, the ids with
    fewer usable images than `max_per_id`. Cached per checkpoint file so transfer
    runs do not recompute.
    """
    root = Path(root)
    ckpt = getattr(recognizer, "ckpt_path", None)

    # Collect the exact image files and face crops actually used for each person
    candidates_by_person: dict[str, list[tuple[Path, np.ndarray]]] = {}
    skipped_by_person: dict[str, int] = {}
    used_records: list[str] = []

    for person in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        valid_items, skipped = [], 0
        for f in list_images(person)[:max_per_id * 3]:
            if len(valid_items) >= max_per_id:
                break
            img = cv2.imread(str(f))
            bbox = detector.detect(img) if img is not None else None
            if bbox is None:
                skipped += 1
                continue
            face, _ = enhance(crop(img, bbox))
            if face.size == 0:
                skipped += 1
                continue
            valid_items.append((f, face))
            st = f.stat()
            rel = f.relative_to(root).as_posix()
            used_records.append(f"{rel}:{st.st_size}:{st.st_mtime_ns}")
        candidates_by_person[person.name] = valid_items
        skipped_by_person[person.name] = skipped

    used_hash = hashlib.sha1("\n".join(used_records).encode()).hexdigest()[:12]
    key = hashlib.sha1(f"{root.resolve()}|{ckpt}|{max_per_id}|{used_hash}".encode()).hexdigest()[:12]
    cache = (cache_dir / f"gallery_{key}.npz") if cache_dir else None
    if cache and cache.exists() and (ckpt is None or Path(str(ckpt)).exists()):
        data = np.load(cache, allow_pickle=True)
        return Gallery(dict(data["embeddings"].item())), dict(data["report"].item())

    embeddings, report = {}, {}
    for person_name, valid_items in candidates_by_person.items():
        embs = [recognizer.extract_embedding(face) for _, face in valid_items]
        if embs:
            embeddings[person_name] = np.stack(embs)
        report[person_name] = {"used": len(embs), "skipped_no_face": skipped_by_person[person_name]}
    report["uneven"] = sorted(k for k, v in report.items() if v["used"] < max_per_id)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, embeddings=np.array(embeddings, dtype=object), report=np.array(report, dtype=object))
    return Gallery(embeddings), report
