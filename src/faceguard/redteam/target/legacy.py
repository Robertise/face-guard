"""The coursework system that the red-team study attacked, kept so its results stay reproducible.

Every recorded attack and defense (``docs/redteam/EXPERIMENTS.md``) was measured against this
system, and the attacks were optimised *through* it (white-box), so it must not change:

* **recogniser** ``method3``: FaceCNN + ArcFace head, 112 x 112 input scaled to [-1, 1],
  512-d L2-normalised embedding, cosine similarity, accept at 0.5, best match per identity;
* **liveness**: the Run 3 MobileNetV3 model with the calibrated crop, the distance gate and
  the temporal smoother (the same pieces the FaceGuard pipeline uses, see
  :mod:`faceguard.liveness`);
* **lighting enhancer**: :mod:`.legacy_enhancer`;
* **crop**: the detector box padded by 15% on each side.

This module used to live in ``backend/face_recognizer.py``, ``backend/processing.py`` and
``liveness/liveness_detector.py``. It is a move, not a rewrite: the networks, preprocessing
and decision rules are line-for-line the same; only the imports, the checkpoint loading
(explicit ``weights_only``) and the face detector (MediaPipe Tasks, which gives the same boxes,
see :mod:`faceguard.redteam.target.faces`) changed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from faceguard.liveness import CropSettings, LivenessSmoother, face_size_status, preprocess
from faceguard.liveness import crop_face as liveness_crop
from faceguard.liveness.gate import GateStatus
from faceguard.redteam import config
from faceguard.redteam.target.legacy_enhancer import LegacyEnhancer

EMBED_DIM = 512
IMG_SIZE = 112
DEVICE = torch.device("cpu")
CROP_PAD = 0.15  # the old backend padded the detector box by 15% per side


# --------------------------------------------------------------------------------------------
# Recogniser (method1 to method5 of the coursework; method3 is the one under attack)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Preprocess:
    """Input contract of a recogniser: square side and per-channel RGB normalisation on [0, 1]."""

    size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


# Methods 1-4 (FaceCNN): 112 x 112, (x/255 - 0.5)/0.5, i.e. [-1, 1].
CNN_PREPROCESS = Preprocess(IMG_SIZE, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
# Method 5 (ViT-B/16): 224 x 224, ImageNet statistics.
VIT_PREPROCESS = Preprocess(224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def preprocess_face(face_bgr: np.ndarray, pre: Preprocess = CNN_PREPROCESS) -> torch.Tensor:
    """BGR crop of any size -> (1, 3, size, size) normalised tensor (bilinear resize)."""
    import cv2

    resized = cv2.resize(face_bgr, (pre.size, pre.size))  # INTER_LINEAR
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - np.array(pre.mean, np.float32)) / np.array(pre.std, np.float32)
    transposed = np.transpose(norm, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(transposed)).unsqueeze(0).to(DEVICE)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool: bool = False) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.net(x) + x, True)


class FaceCNN(nn.Module):
    def __init__(self, embed_dim: int = EMBED_DIM) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, True),
            ConvBlock(32, 64, True),
            ResBlock(64),
            ConvBlock(64, 128, True),
            ResBlock(128),
            ConvBlock(128, 256, True),
            ResBlock(256),
            ConvBlock(256, 512, True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.emb_head = nn.Sequential(
            nn.Flatten(), nn.Linear(512, embed_dim), nn.BatchNorm1d(embed_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.emb_head(self.features(x)), p=2, dim=1)


class ArcFaceHead(nn.Module):
    def __init__(
        self, embed_dim: int = EMBED_DIM, num_classes: int = 4000, s: float = 64.0, m: float = 0.5
    ) -> None:
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cos_theta = F.linear(embeddings, w_norm).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        if labels is None:
            return self.s * cos_theta
        sin_theta = torch.sqrt(1.0 - cos_theta**2)
        cos_theta_m = cos_theta * self.cos_m - sin_theta * self.sin_m
        cos_theta_m = torch.where(cos_theta > self.th, cos_theta_m, cos_theta - self.mm)
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        return (one_hot * cos_theta_m + (1.0 - one_hot) * cos_theta) * self.s


class FaceCNN_ArcFace(nn.Module):  # noqa: N801 - the checkpoints' class name
    def __init__(
        self, num_classes: int = 4000, embed_dim: int = EMBED_DIM, s: float = 64.0, m: float = 0.5
    ) -> None:
        super().__init__()
        self.backbone = FaceCNN(embed_dim)
        self.head = ArcFaceHead(embed_dim, num_classes, s=s, m=m)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None):
        emb = self.backbone(x)
        return self.head(emb, labels), emb

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class FaceCNN_Classifier(nn.Module):  # noqa: N801
    def __init__(self, num_classes: int = 4000, embed_dim: int = EMBED_DIM) -> None:
        super().__init__()
        self.backbone = FaceCNN(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor):
        emb = self.backbone(x)
        return self.classifier(emb), emb

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class FaceCNN_Triplet(nn.Module):  # noqa: N801
    """Methods 2 and 4: the backbone alone (triplet loss, no classification head)."""

    def __init__(self, embed_dim: int = EMBED_DIM) -> None:
        super().__init__()
        self.backbone = FaceCNN(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class FaceViT_ArcFace(nn.Module):  # noqa: N801
    """Method 5: ViT-B/16 (timm) -> Linear(768, 512, no bias) -> BN -> L2. Needs ``timm``."""

    def __init__(self, num_classes: int = 4000, embed_dim: int = EMBED_DIM) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("method5 (ViT-B/16) needs timm: pip install timm") from exc
        self.backbone = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
        self.emb_head = nn.Sequential(
            nn.Linear(self.backbone.num_features, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
        )
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.emb_head(self.backbone(x)), p=2, dim=1)

    def forward(self, x: torch.Tensor):
        emb = self.get_embedding(x)
        return F.linear(emb, F.normalize(self.weight, p=2, dim=1)), emb


def unwrap_state(obj: Any) -> dict:
    """A plain state dict from a checkpoint ({'state_dict': ...} and 'module.' prefixes too)."""
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    state = dict(obj)
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module.") :]: v for k, v in state.items()}
    return state


def build_model_for_state(state: dict) -> tuple[nn.Module, Preprocess, str]:
    """The architecture a state dict belongs to, its preprocessing and a short name."""
    keys = set(state)
    if {"backbone.cls_token", "backbone.pos_embed"} & keys:
        return FaceViT_ArcFace(state["weight"].shape[0]), VIT_PREPROCESS, "FaceViT_ArcFace"
    if "head.weight" in keys:
        return FaceCNN_ArcFace(state["head.weight"].shape[0]), CNN_PREPROCESS, "FaceCNN_ArcFace"
    if "classifier.weight" in keys:
        return (
            FaceCNN_Classifier(state["classifier.weight"].shape[0]),
            CNN_PREPROCESS,
            "FaceCNN_Classifier",
        )
    if any(k.startswith("backbone.features.") for k in keys):
        return FaceCNN_Triplet(), CNN_PREPROCESS, "FaceCNN_Triplet"
    raise ValueError(f"unknown checkpoint layout; first keys: {sorted(keys)[:8]}")


def load_state(path: str | Path) -> dict:
    """Load a recogniser checkpoint. Plain state dicts load with ``weights_only=True``.

    Some coursework checkpoints were saved as a dict that also holds training metadata; those
    are retried with ``weights_only=False``, which runs pickle code, so only load files you made.
    """
    try:
        obj = torch.load(str(path), map_location=DEVICE, weights_only=True)
    except Exception:  # noqa: BLE001 - torch raises several types for non-tensor pickles
        obj = torch.load(str(path), map_location=DEVICE, weights_only=False)
    return unwrap_state(obj)


class LegacyRecognizer:
    """The attacked recogniser (``method3`` by default). Embeddings are L2-normalised.

    ``ckpt_path`` picks another coursework method's weights (the old transfer study).
    ``strict`` stops on a missing checkpoint or on any missing/unexpected key instead of running
    with partly random weights; it is on by default.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        ckpt_path: str | Path | None = None,
        strict: bool = True,
    ) -> None:
        self.threshold = threshold
        self.ckpt_path = Path(ckpt_path) if ckpt_path else config.recognizer_checkpoint()
        self.strict = bool(strict)
        self._model: nn.Module | None = None
        self.preprocess = CNN_PREPROCESS
        self.arch: str | None = None
        self.load_report: dict = {}
        self._load_model()

    def _load_model(self) -> None:
        if not self.ckpt_path.exists():
            if self.strict:
                raise FileNotFoundError(
                    f"[LegacyRecognizer] checkpoint not found: {self.ckpt_path}"
                )
            print(f"[LegacyRecognizer] WARNING: no checkpoint at {self.ckpt_path}; random weights.")
            self._model = FaceCNN_ArcFace(num_classes=4000).to(DEVICE).eval()
            self.arch = "FaceCNN_ArcFace (random)"
            self.load_report = {"random_weights": True}
            return

        state = load_state(self.ckpt_path)
        model, self.preprocess, self.arch = build_model_for_state(state)
        res = model.load_state_dict(state, strict=False)
        self.load_report = {
            "arch": self.arch,
            "keys": len(state),
            "missing_keys": list(res.missing_keys),
            "unexpected_keys": list(res.unexpected_keys),
            "input_size": self.preprocess.size,
        }
        if res.missing_keys or res.unexpected_keys:
            msg = (
                f"[LegacyRecognizer] {self.ckpt_path} -> {self.arch}: "
                f"{len(res.missing_keys)} missing keys {res.missing_keys[:5]}, "
                f"{len(res.unexpected_keys)} unexpected keys {res.unexpected_keys[:5]}"
            )
            if self.strict:
                raise RuntimeError(msg + " (strict load: stopping)")
            print("WARNING: " + msg)
        self._model = model.to(DEVICE).eval()
        print(
            f"[LegacyRecognizer] loaded {self.ckpt_path} ({self.arch}, "
            f"{self.preprocess.size}x{self.preprocess.size})"
        )

    @torch.no_grad()
    def extract_embedding(self, face_bgr: np.ndarray) -> np.ndarray:
        """512-d L2-normalised embedding of a BGR face crop."""
        tensor = preprocess_face(face_bgr, self.preprocess)
        return self._model.get_embedding(tensor).cpu().numpy().squeeze()

    def find_match(self, query_emb: np.ndarray, db_embeddings: list[dict]) -> dict:
        """Best identity by max cosine over its enrolled embeddings; matched if >= threshold.

        ``db_embeddings``: list of {employee_id, name, angle, embedding}.
        """
        if not db_embeddings:
            return {"matched": False, "employee_id": None, "name": None, "similarity": 0.0}
        scores: dict[str, dict] = {}
        for entry in db_embeddings:
            sim = float(np.dot(query_emb, entry["embedding"]))
            eid = entry["employee_id"]
            if eid not in scores or sim > scores[eid]["similarity"]:
                scores[eid] = {"employee_id": eid, "name": entry["name"], "similarity": sim}
        best = max(scores.values(), key=lambda x: x["similarity"])
        best["matched"] = best["similarity"] >= self.threshold
        return best


# --------------------------------------------------------------------------------------------
# Liveness (Run 3), with the coursework's configuration file
# --------------------------------------------------------------------------------------------

#: Used when ``checkpoints/liveness_config.json`` is absent: the values saved with Run 3.
DEFAULT_LIVENESS_CONFIG: dict[str, Any] = {
    "live_index": 0,
    "threshold": 0.1678,
    "crop": {"scale_w": 0.88, "scale_h": 1.33, "shift_x": -0.03, "shift_y": -0.13},
    "smoothing": {
        "enabled": True,
        "window_s": 1.5,
        "t_on": 0.20,
        "t_off": 0.05,
        "min_frames": 3,
        "reset_s": 1.0,
        "jump_ratio": 0.5,
    },
    "gate": {"enabled": True, "min_ratio": 0.22, "max_ratio": 0.70},
}


class LegacyLiveness:
    """Run 3 liveness: ``check(frame)`` -> (is_real, p_live, 'Real'|'Fake'|'No Face', box).

    Weights: ``checkpoints/liveness_best.pth`` through the torch network (bit-identical to the
    coursework model) when present, otherwise ``models/liveness.onnx`` (max logit difference
    4.5e-5 on 110 real crops, same decisions).
    """

    def __init__(
        self,
        threshold: float | None = None,
        checkpoint: str | Path | None = None,
        config_path: str | Path | None = None,
        onnx_path: str | Path | None = None,
        detector: Any = None,
        device: Any = None,  # accepted for the old signature; inference runs on the CPU
    ) -> None:
        ckpt = Path(checkpoint) if checkpoint else config.liveness_checkpoint()
        cfg_file = Path(config_path) if config_path else ckpt.parent / "liveness_config.json"
        self.config: dict[str, Any] = (
            json.loads(cfg_file.read_text(encoding="utf-8"))
            if cfg_file.is_file()
            else json.loads(json.dumps(DEFAULT_LIVENESS_CONFIG))
        )
        self.crop_settings = CropSettings(**self.config["crop"])
        self.live_index = int(self.config.get("live_index", 0))
        self.threshold = float(threshold if threshold is not None else self.config["threshold"])
        self.ckpt_path = ckpt
        if ckpt.is_file():
            from faceguard.models.liveness import load_checkpoint

            net = load_checkpoint(ckpt)

            def predict(batch: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    return net(torch.from_numpy(batch)).numpy()[0]

            self._predict = predict
            self.backend = "torch"
        else:
            from faceguard.stages.liveness import OnnxPredictor

            model = Path(onnx_path) if onnx_path else config.models_dir() / "liveness.onnx"
            if not model.is_file():
                raise FileNotFoundError(
                    f"no liveness weights: neither {ckpt} nor {model} exists "
                    "(run `faceguard export liveness` or copy the checkpoint)"
                )
            self._predict = OnnxPredictor(model)
            self.backend = "onnx"
        self._detector = detector

    @property
    def detector(self):
        if self._detector is None:
            from faceguard.redteam.target.faces import FaceDetector

            self._detector = FaceDetector()
        return self._detector

    def detect_face(self, img_bgr: np.ndarray) -> list[int] | None:
        return self.detector.detect(img_bgr)

    def check_face(self, face_bgr: np.ndarray) -> tuple[bool, float, str]:
        logits = np.asarray(self._predict(preprocess(face_bgr)), dtype=np.float64)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        confidence = float(probs[self.live_index])
        is_real = confidence >= self.threshold
        return is_real, confidence, "Real" if is_real else "Fake"

    def check(self, img_bgr: np.ndarray) -> tuple[bool, float, str, list[int] | None]:
        bbox = self.detect_face(img_bgr)
        if bbox is None:
            return False, 0.0, "No Face", None
        patch = liveness_crop(img_bgr, bbox, self.crop_settings)
        if patch is None or patch.size == 0:
            return False, 0.0, "No Face", None
        is_real, confidence, label = self.check_face(patch)
        return is_real, confidence, label, bbox


def make_smoother(cfg: Mapping[str, Any] | None) -> LivenessSmoother | None:
    """The temporal smoother from a liveness config, or None when smoothing is off."""
    if not cfg or not isinstance(cfg, Mapping):
        return None
    smoothing = cfg.get("smoothing")
    if not smoothing or not isinstance(smoothing, Mapping) or not smoothing.get("enabled"):
        return None
    return LivenessSmoother(**{k: v for k, v in smoothing.items() if k != "enabled"})


def liveness_decision(
    live: LegacyLiveness,
    frame_bgr: np.ndarray,
    smoother: LivenessSmoother,
    t: float,
) -> tuple[bool, bool, dict | None, list[int] | None]:
    """Distance gate, then the smoother: (face_found, is_real, {label, score, raw_score}, box)."""
    _, p, label_raw, bbox = live.check(frame_bgr)
    if label_raw == "No Face":
        smoother.update(t, None, None)
        return False, False, None, None

    gate = live.config.get("gate") if isinstance(live.config, dict) else None
    if gate and isinstance(gate, dict) and gate.get("enabled"):
        status = face_size_status(
            bbox,
            frame_bgr.shape[1],
            float(gate.get("min_ratio", 0.22)),
            float(gate.get("max_ratio", 0.70)),
        )
        if status is GateStatus.TOO_FAR:
            return (
                True,
                False,
                {"label": "Move closer", "score": round(p, 3), "raw_score": round(p, 3)},
                bbox,
            )
        if status is GateStatus.TOO_CLOSE:
            return (
                True,
                False,
                {"label": "Move back", "score": round(p, 3), "raw_score": round(p, 3)},
                bbox,
            )

    state, mean = smoother.update(t, p, bbox)
    score = mean if mean is not None else p
    return (
        True,
        state == "Real",
        {"label": str(state), "score": round(score, 3), "raw_score": round(p, 3)},
        bbox,
    )


# --------------------------------------------------------------------------------------------
# Crop and enhancer
# --------------------------------------------------------------------------------------------


def crop_face_from_bbox(
    frame: np.ndarray, bbox: Sequence[int], pad: float = CROP_PAD
) -> np.ndarray:
    """The detector box padded by ``pad`` of its size on each side, clipped to the frame."""
    x, y, w, h = bbox
    height, width = frame.shape[:2]
    dx, dy = int(w * pad), int(h * pad)
    return frame[max(0, y - dy) : min(height, y + h + dy), max(0, x - dx) : min(width, x + w + dx)]


_ENHANCER: LegacyEnhancer | None = None


def enhance_inference_crop(face_bgr: np.ndarray) -> tuple[np.ndarray, dict | None]:
    """The enhancer exactly as the old check-in applied it (bypassed in normal light)."""
    global _ENHANCER
    if _ENHANCER is None:
        _ENHANCER = LegacyEnhancer()
    try:
        return _ENHANCER.enhance(face_bgr)
    except Exception:  # noqa: BLE001 - the old pipeline never failed a frame on the enhancer
        return face_bgr, {
            "applied": False,
            "reason": "enhancement failure; original retained",
            "fallback_used": True,
        }
