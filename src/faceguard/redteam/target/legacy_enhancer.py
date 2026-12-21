"""The coursework lighting enhancer, kept as part of the system the red-team study attacked.

The recorded attacks and defenses ran through this enhancer: it rewrites face crops that are
badly under- or over-exposed (in the held-out H09 evaluation it fired on 4 of 1,200 rows, all
frames that the EOT augmentation had darkened). To reproduce those numbers the attacked system
must stay byte-for-byte the same, so this module is a faithful copy of the deterministic path of
the old ``extreme_cond_enhancer`` package.

Two simplifications, both no-ops for the recorded runs:

* the optional learned reconstruction model is gone; it was disabled unless
  ``LIGHTING_ENHANCER_ENABLE_RECONSTRUCTION`` was set, and it never was;
* the ``LIGHTING_ENHANCER_*`` environment overrides are gone; the defaults below are the values
  every recorded run used.

The FaceGuard pipeline has its own, newer lighting stage (:mod:`faceguard.stages.lighting`).

How it decides (all on LAB ``L`` in 0..255):

1. *Condition*: ``too_dark`` if mean L < 55 or more than 22% of pixels are near black;
   ``too_bright`` if mean L > 205 or more than 18% are near white; otherwise ``normal``,
   and the crop is returned unchanged.
2. *Candidate*: luma-preserving colour scaling (bilateral smoothing, percentile stretch,
   adaptive gamma towards a target median, per-pixel gain, denoise when dark, CLAHE on L).
3. *Quality gate*: keep the candidate only if its exposure/clipping/contrast/sharpness score
   is not worse than the original's by more than 0.02 and its colour shift is small.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

_MIN_DYNAMIC_RANGE = 8.0
_EPS = 1e-3


@dataclass(frozen=True, slots=True)
class LegacyEnhancerConfig:
    dark_brightness_threshold: float = 55.0
    bright_brightness_threshold: float = 205.0
    dark_clip_ratio_threshold: float = 0.22
    bright_clip_ratio_threshold: float = 0.18
    near_black: int = 12
    near_white: int = 243
    min_face_side: int = 8
    dark_target_level: float = 0.42
    bright_target_level: float = 0.60
    min_gamma: float = 0.40
    max_gamma: float = 1.80
    max_gain: float = 6.0
    denoise_strength: float = 4.0
    clahe_clip_limit: float = 1.4
    clahe_grid_size: int = 4
    max_color_shift: float = 24.0
    min_quality_gain: float = -0.02


def _robust_stretch(luma: np.ndarray, lower: float, upper: float) -> np.ndarray:
    if upper - lower < _MIN_DYNAMIC_RANGE:
        return luma.astype(np.float32, copy=True)
    return np.clip(255.0 * (luma - lower) / max(upper - lower, _EPS), 0.0, 255.0).astype(np.float32)


def _adaptive_gamma(stretched: np.ndarray, target: float, lo: float, hi: float) -> float:
    median = float(np.clip(np.median(stretched) / 255.0, _EPS, 1.0 - _EPS))
    target = float(np.clip(target, _EPS, 1.0 - _EPS))
    return float(np.clip(np.log(target) / np.log(median), lo, hi))


def color_scaling(
    image_bgr: np.ndarray, condition: str, config: LegacyEnhancerConfig
) -> tuple[np.ndarray, dict[str, float]]:
    """Exposure-corrected crop and the parameters that produced it."""
    import cv2

    luma = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.bilateralFilter(luma, 5, 12.0, 3.0)
    low, high = (float(v) for v in np.percentile(smooth, (2, 98)))
    info = {"p02": round(low, 3), "p98": round(high, 3), "gamma": 1.0, "mean_gain": 1.0}

    if condition == "too_dark":
        gamma_range = (config.min_gamma, 1.0)
        target = config.dark_target_level
    elif condition == "too_bright":
        gamma_range = (1.0, config.max_gamma)
        target = config.bright_target_level
    else:
        return image_bgr.copy(), info

    stretched = _robust_stretch(smooth, low, high)
    gamma = _adaptive_gamma(stretched, target, *gamma_range)
    mapped = 255.0 * np.power(stretched / 255.0, gamma)
    gain = np.clip(mapped / np.maximum(smooth, 1.0), 0.0, config.max_gain)
    output = np.clip(image_bgr.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)

    if condition == "too_dark" and config.denoise_strength > 0:
        h = float(config.denoise_strength)
        output = cv2.fastNlMeansDenoisingColored(output, None, h, h, 5, 15)

    if config.clahe_clip_limit > 0:
        lab = cv2.cvtColor(output, cv2.COLOR_BGR2LAB)
        grid = max(1, config.clahe_grid_size)
        clahe = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=(grid, grid))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        output = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    info.update(gamma=round(gamma, 4), mean_gain=round(float(gain.mean()), 4))
    return output, info


class LegacyEnhancer:
    """Enhance only extreme exposures; normal crops come back byte-for-byte."""

    def __init__(self, config: LegacyEnhancerConfig | None = None) -> None:
        self.config = config or LegacyEnhancerConfig()

    def _stats(self, image: np.ndarray) -> dict[str, float]:
        import cv2

        lab_l = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return {
            "brightness": float(lab_l.mean()),
            "contrast": float(lab_l.std()),
            "black_clip": float(np.mean(lab_l <= self.config.near_black)),
            "white_clip": float(np.mean(lab_l >= self.config.near_white)),
            "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        }

    def _condition(self, stats: dict[str, float]) -> str:
        c = self.config
        if (
            stats["brightness"] < c.dark_brightness_threshold
            or stats["black_clip"] > c.dark_clip_ratio_threshold
        ):
            return "too_dark"
        if (
            stats["brightness"] > c.bright_brightness_threshold
            or stats["white_clip"] > c.bright_clip_ratio_threshold
        ):
            return "too_bright"
        return "normal"

    def _quality(self, candidate: np.ndarray, original: np.ndarray) -> float:
        import cv2

        if (
            candidate.shape != original.shape
            or candidate.dtype != np.uint8
            or not np.isfinite(candidate).all()
        ):
            return -1e9
        s = self._stats(candidate)
        orig_lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
        cand_lab = cv2.cvtColor(candidate, cv2.COLOR_BGR2LAB)
        color_shift = float(
            np.mean(
                np.abs(
                    cand_lab[:, :, 1:].astype(np.float32) - orig_lab[:, :, 1:].astype(np.float32)
                )
            )
        )
        if color_shift > self.config.max_color_shift:
            return -1e9
        exposure = 1.0 - min(abs(s["brightness"] - 128.0) / 128.0, 1.0)
        clipping = 1.0 - min(s["black_clip"] + s["white_clip"], 1.0)
        contrast = min(s["contrast"] / 64.0, 1.0)
        blur = min(s["blur"] / 80.0, 1.0)
        return (
            0.43 * exposure + 0.27 * clipping + 0.20 * contrast + 0.10 * blur - color_shift / 500.0
        )

    @staticmethod
    def _metadata(
        applied: bool,
        condition: str,
        before: dict[str, float],
        after: dict[str, float],
        quality: float,
        reason: str,
        color: bool = False,
        fallback: bool = False,
        started: float | None = None,
        transform: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        latency = 0.0 if started is None else (time.perf_counter() - started) * 1000.0
        return {
            "applied": applied,
            "condition": condition,
            "brightness_before": round(before["brightness"], 3),
            "brightness_after": round(after["brightness"], 3),
            "contrast_before": round(before["contrast"], 3),
            "contrast_after": round(after["contrast"], 3),
            "color_scale_applied": color,
            "deep_reconstruction_applied": False,
            "quality_score": round(float(quality), 4),
            "fallback_used": fallback,
            "reason": reason,
            "transform": transform or {},
            "latency_ms": round(latency, 3),
        }

    def enhance(self, face_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Same-shape BGR image plus diagnostics; never raises."""
        started = time.perf_counter()
        fallback = (
            np.asarray(face_bgr).copy()
            if isinstance(face_bgr, np.ndarray)
            else np.empty((0, 0, 3), np.uint8)
        )
        zero = {
            "brightness": 0.0,
            "contrast": 0.0,
            "black_clip": 0.0,
            "white_clip": 0.0,
            "blur": 0.0,
        }
        try:
            if fallback.ndim != 3 or fallback.shape[2] != 3 or fallback.size == 0:
                return fallback, self._metadata(
                    False, "normal", zero, zero, 0.0, "invalid BGR image", fallback=True
                )
            if fallback.dtype != np.uint8:
                fallback = np.clip(fallback, 0, 255).astype(np.uint8)
            if min(fallback.shape[:2]) < self.config.min_face_side:
                s = self._stats(fallback)
                return fallback, self._metadata(
                    False, "normal", s, s, 0.0, "image is too small", fallback=True
                )
            before = self._stats(fallback)
            condition = self._condition(before)
            original_quality = self._quality(fallback, fallback)
            if condition == "normal":
                return fallback, self._metadata(
                    False,
                    condition,
                    before,
                    before,
                    original_quality,
                    "normal lighting; bypassed",
                    started=started,
                )
            scaled, transform = color_scaling(fallback, condition, self.config)
            candidates = [
                (fallback, False, "quality gate retained original"),
                (scaled, True, "deterministic color scaling"),
            ]
            chosen, color, reason = max(candidates, key=lambda c: self._quality(c[0], fallback))
            quality = self._quality(chosen, fallback)
            if quality < original_quality + self.config.min_quality_gain:
                chosen, color, reason, quality = (
                    fallback,
                    False,
                    "quality gate rejected enhancement",
                    original_quality,
                )
            after = self._stats(chosen)
            return chosen, self._metadata(
                color,
                condition,
                before,
                after,
                quality,
                reason,
                color,
                chosen is fallback,
                started,
                transform if color else None,
            )
        except Exception:
            return fallback, self._metadata(
                False,
                "normal",
                zero,
                zero,
                0.0,
                "enhancement failure; original retained",
                fallback=True,
                started=started,
            )
