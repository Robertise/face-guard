"""
live.py - Per-frame engine for the live defense demo on the Check-in page.

Reproduces the per-frame evaluation logic of `innovation.demo.render.render_demo`
for interactive webcam frames across three defenses (none, purifier, certified)
and optional digital glasses overlays (none, frame, ring).
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.env import load_env_file

load_env_file()

# Respect TORCH_THREADS before torch initializes thread pools, matching backend.processing.
_TORCH_THREADS = os.environ.get("TORCH_THREADS")
if _TORCH_THREADS:
    os.environ.setdefault("OMP_NUM_THREADS", _TORCH_THREADS)
    os.environ.setdefault("MKL_NUM_THREADS", _TORCH_THREADS)

import cv2
import numpy as np
import torch

if _TORCH_THREADS:
    torch.set_num_threads(int(_TORCH_THREADS))

from backend.face_recognizer import FaceRecognizer
from innovation import config as innovation_config
from innovation.attacks.adv_glasses import faces
from innovation.attacks.adv_glasses import glasses as glasses_mod
from innovation.attacks.adv_glasses.evaluate import jpeg, liveness_step, paint
from innovation.defense.adaptive import EYES_PRIME, H_PRIME, W_PRIME, paint_padded, similarity_padded
from innovation.defense.band import band_in_crop, load_band_template
from innovation.defense.eval_certified import (
    DEFAULT_CHECKPOINT,
    DEFAULT_EXTRA_GALLERY,
    DEFAULT_GALLERY,
    DEFAULT_MASKSET_DIR,
    build_branch_gallery,
    load_adaptive_assets,
    transform_branch_crop,
)
from innovation.defense.eval_purifier import (
    build_gallery_for_mode,
    load_attack_assets,
    score_against_gallery,
    transform_crop112,
)
from innovation.defense.maskset import load_maskset
from innovation.defense.purifier import load_purifier_checkpoint
from innovation.defense.train_inpainter import load_inpainter_checkpoint
from innovation.defense.train_student import load_student
from innovation.demo.render import format_display_name

# Names shown in the live web demo only. Gallery ids (owner, p01) and the labels in
# render.py's videos stay as they are.
LIVE_DISPLAY_NAMES: dict[str, str] = {"owner": "Huy", "p01": "Nam"}


def live_display_name(person_id: str) -> str:
    return LIVE_DISPLAY_NAMES.get(person_id, format_display_name(person_id))
from liveness.liveness_detector import LivenessDetector
from liveness.temporal import make_smoother

DEFAULT_PURIFIER_CKPT = Path("results/innovation/20261112_004047_purifier_train/best.pt")
DEFAULT_INPAINTER_CKPT = Path("results/innovation/20261115_144634_inpainter_train/best.pt")
DEFAULT_STUDENT_CKPT = Path("results/innovation/20261118_135729_student_train/best.pt")
THRESHOLD = 0.5

_UNSET = object()


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute() or path.exists():
        return path
    cand = REPO_ROOT / path
    return cand if cand.exists() else path


def _is_adaptive_run(run_path: Path) -> bool:
    name = run_path.name.lower()
    return "adaptive" in name or "ada" in name


def inspect_attack_slot(run_path: Optional[str | Path]) -> dict[str, Any]:
    """Check whether an attack run folder is configured and readable without loading weights."""
    if not run_path:
        return {"available": False, "victim": None, "adaptive": False, "path": None}
    p = _resolve_path(run_path)
    adaptive = _is_adaptive_run(p)
    attack_json = p / "attack.json"
    tex_pt = p / "texture.pt"
    extra_file = (p / "mask.png") if adaptive else (p / "colormap.json")
    if not p.is_dir() or not attack_json.is_file() or not tex_pt.is_file() or not extra_file.is_file():
        return {"available": False, "victim": None, "adaptive": adaptive, "path": p}
    try:
        meta = json.loads(attack_json.read_text(encoding="utf-8"))
    except Exception:
        return {"available": False, "victim": None, "adaptive": adaptive, "path": p}
    return {
        "available": True,
        "victim": meta.get("victim"),
        "adaptive": adaptive,
        "path": p,
    }


def consensus_decision(
    branch_rows: dict[str, dict[str, Any]] | list[dict[str, Any]],
    branches: list[str],
    require_live: bool = True,
) -> Optional[str]:
    """
    Consensus accept rule matching render.py / eval_certified.py:
    Every branch in `branches` must have eyes_ok (truthy) and a non-empty match_id
    (top-1 with similarity >= 0.5), all the same id, and liveness real (if require_live=True).
    """
    if not branches:
        return None

    if isinstance(branch_rows, list):
        branch_map = {r["branch"]: r for r in branch_rows if "branch" in r}
    else:
        branch_map = branch_rows

    first_match = None
    for br in branches:
        r = branch_map.get(br)
        if not r or not int(r.get("eyes_ok", 0)):
            return None
        m_id = r.get("match_id", "")
        if not m_id:
            return None
        if first_match is None:
            first_match = m_id
        elif m_id != first_match:
            return None

    if require_live:
        is_real_ok = all(
            int(branch_map[br].get("is_real", 1)) == 1
            for br in branches
            if br in branch_map
        )
        if not is_real_ok:
            return None

    return first_match


def _load_slot(run_path: Optional[str | Path]) -> Optional[dict[str, Any]]:
    info = inspect_attack_slot(run_path)
    if not info["available"]:
        return None
    p: Path = info["path"]
    try:
        if info["adaptive"]:
            assets = load_adaptive_assets(p)
            attack_type = "adaptive"
        else:
            assets = load_attack_assets(p)
            attack_type = "glasses"
        return {
            "type": attack_type,
            "assets": assets,
            "victim": assets.get("victim"),
            "run_dir": str(p),
        }
    except Exception as exc:
        print(f"[LiveEngine] WARNING: failed to load attack slot {p}: {exc}")
        return None


_SPRITE_CACHE: dict[str, dict[str, Any]] = {}


def overlay_sprite(run_path: Optional[str | Path]) -> Optional[dict[str, Any]]:
    """Display-only RGBA picture of an attack's glasses in template space, for the browser overlay.

    The browser draws it on the live video with its own eye landmarks. It is close to what the
    backend pastes (same texture and mask, resampled to the template like glasses.render does),
    but it is never scored; decisions always come from the backend paste.
    Returns {png (data URL), width, height, eyes [[x,y],[x,y]] in sprite pixels}, or None.
    """
    info = inspect_attack_slot(run_path)
    if not info["available"]:
        return None
    key = str(info["path"])
    if key in _SPRITE_CACHE:
        return _SPRITE_CACHE[key]
    slot = _load_slot(info["path"])
    if slot is None:
        return None
    if slot["type"] == "adaptive":
        tw, th, eyes = W_PRIME, H_PRIME, EYES_PRIME
    else:
        tw, th, eyes = glasses_mod.TEMPLATE_W, glasses_mod.TEMPLATE_H, glasses_mod.EYES
    tex = slot["assets"]["seen"].detach().float().cpu()
    if tex.shape[-2:] != (th, tw):
        tex = torch.nn.functional.interpolate(tex[None], size=(th, tw), mode="bilinear", align_corners=False)[0]
    mask = slot["assets"]["mask"].detach().float().cpu()
    if mask.shape[-2:] != (th, tw):
        mask = torch.nn.functional.interpolate(mask[None], size=(th, tw), mode="bilinear", align_corners=False)[0]
    rgb = (tex.clamp(0, 1) * 255.0).round().byte().permute(1, 2, 0).numpy()
    alpha = (mask[0].clamp(0, 1) * 255.0).round().byte().numpy()
    bgra = np.dstack([rgb[..., ::-1], alpha])
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        return None
    out = {
        "png": "data:image/png;base64," + base64.b64encode(buf).decode("ascii"),
        "width": int(tw),
        "height": int(th),
        "eyes": [[float(x), float(y)] for x, y in np.asarray(eyes, dtype=np.float64)],
        "victim": slot["victim"],
    }
    _SPRITE_CACHE[key] = out
    return out


class LiveEngine:
    """Loads models, galleries, and attack slots once and runs per-frame defense evaluation."""

    def __init__(
        self,
        frame_run: Any = _UNSET,
        ring_run: Any = _UNSET,
        gallery: str | Path = DEFAULT_GALLERY,
        extra_gallery: Optional[list[str | Path]] = None,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        purifier_ckpt: str | Path = DEFAULT_PURIFIER_CKPT,
        inpainter_ckpt: str | Path = DEFAULT_INPAINTER_CKPT,
        student_ckpt: str | Path = DEFAULT_STUDENT_CKPT,
        certified_set: str = "G16,F",
        device: str = "cpu",
    ):
        t_env = os.environ.get("TORCH_THREADS")
        if t_env:
            torch.set_num_threads(int(t_env))

        self._lock = threading.Lock()
        self.device = device

        if frame_run is _UNSET:
            frame_run = innovation_config.live_frame_run()
        if ring_run is _UNSET:
            ring_run = innovation_config.live_ring_run()

        certified_masks = [m.strip() for m in re.split(r"[,\s+]+", certified_set) if m.strip()]
        self.certified_masks = certified_masks or ["G16", "F"]

        cache_dir = REPO_ROOT / "results" / "innovation" / "_cache"
        gal_path = _resolve_path(gallery)
        extra_gal_list = (
            [_resolve_path(eg) for eg in extra_gallery]
            if extra_gallery is not None
            else [_resolve_path(DEFAULT_EXTRA_GALLERY)]
        )

        # Common detectors and models
        self.detector = faces.FaceDetector()
        self.eyes_finder = faces.EyeLandmarks()
        self.recognizer = FaceRecognizer(threshold=THRESHOLD, ckpt_path=_resolve_path(checkpoint), strict=True)
        self.live_detector = LivenessDetector(device=device)

        # 1. None gallery
        self.gal_none, _ = build_branch_gallery(
            gallery_dir=gal_path,
            recognizer=self.recognizer,
            detector=self.detector,
            eyes_finder=self.eyes_finder,
            branch_name="none",
            cache_dir=cache_dir,
        )
        for eg in extra_gal_list:
            eg_gal, _ = build_branch_gallery(
                gallery_dir=eg,
                recognizer=self.recognizer,
                detector=self.detector,
                eyes_finder=self.eyes_finder,
                branch_name="none",
                cache_dir=cache_dir,
            )
            self.gal_none.embeddings.update(eg_gal.embeddings)

        # 2. Purifier resources & gallery
        pur_path = _resolve_path(purifier_ckpt)
        self.purifier_model = load_purifier_checkpoint(pur_path, device=device)
        self.band_tmpl = load_band_template()
        pur_tag = str(pur_path.resolve())
        gal_pur, _ = build_gallery_for_mode(
            root=gal_path,
            recognizer=self.recognizer,
            detector=self.detector,
            eyes_finder=self.eyes_finder,
            mode="purifier",
            band_template=self.band_tmpl,
            purifier_model=self.purifier_model,
            purifier_tag=pur_tag,
            device=device,
            cache_dir=cache_dir,
        )
        embs_pur = dict(gal_pur.embeddings)
        for eg in extra_gal_list:
            eg_gal, _ = build_gallery_for_mode(
                root=eg,
                recognizer=self.recognizer,
                detector=self.detector,
                eyes_finder=self.eyes_finder,
                mode="purifier",
                band_template=self.band_tmpl,
                purifier_model=self.purifier_model,
                purifier_tag=pur_tag,
                device=device,
                cache_dir=cache_dir,
            )
            embs_pur.update(eg_gal.embeddings)
        self.gal_purifier = faces.Gallery(embs_pur)

        # 3. Certified resources & galleries
        inp_path = _resolve_path(inpainter_ckpt)
        stu_path = _resolve_path(student_ckpt)
        self.inpainter_model = load_inpainter_checkpoint(inp_path, device=device)
        self.student_model = load_student(stu_path, device=device)
        self.masks_dict = load_maskset(_resolve_path(DEFAULT_MASKSET_DIR))
        inp_tag = str(inp_path.resolve())

        self.galleries_cert: dict[str, faces.Gallery] = {}
        for m_name in self.certified_masks:
            br = f"{m_name}/inpaint"
            m_canvas = self.masks_dict[m_name]
            gal_m, _ = build_branch_gallery(
                gallery_dir=gal_path,
                recognizer=self.student_model,
                detector=self.detector,
                eyes_finder=self.eyes_finder,
                branch_name=br,
                mask_canvas=m_canvas,
                inpainter=self.inpainter_model,
                inpainter_tag=inp_tag,
                device=device,
                cache_dir=cache_dir,
            )
            for eg in extra_gal_list:
                eg_gal, _ = build_branch_gallery(
                    gallery_dir=eg,
                    recognizer=self.student_model,
                    detector=self.detector,
                    eyes_finder=self.eyes_finder,
                    branch_name=br,
                    mask_canvas=m_canvas,
                    inpainter=self.inpainter_model,
                    inpainter_tag=inp_tag,
                    device=device,
                    cache_dir=cache_dir,
                )
                gal_m.embeddings.update(eg_gal.embeddings)
            self.galleries_cert[br] = gal_m

        # 4. Attack slots
        self.slots: dict[str, Optional[dict[str, Any]]] = {
            "frame": _load_slot(frame_run),
            "ring": _load_slot(ring_run),
        }

    @property
    def glasses_available(self) -> dict[str, bool]:
        return {
            "frame": self.slots["frame"] is not None,
            "ring": self.slots["ring"] is not None,
        }

    @property
    def victims(self) -> dict[str, Optional[str]]:
        return {
            "frame": self.slots["frame"]["victim"] if self.slots["frame"] is not None else None,
            "ring": self.slots["ring"]["victim"] if self.slots["ring"] is not None else None,
        }

    def make_smoother(self):
        return make_smoother(self.live_detector.config)

    def process(
        self,
        img_bgr: np.ndarray,
        t_sec: float,
        glasses: str = "none",
        defense: str = "none",
        liveness: bool = True,
        smoother: Any = None,
        on_composited: Optional[Callable[[str], None]] = None,
        composited_quality: int = 70,
    ) -> dict[str, Any]:
        """Run one webcam frame through optional digital attack pasting and the selected defense.

        on_composited, when given, receives the pasted frame (JPEG data URL) as soon as it is
        ready, before face detection and the defense run, so the UI can show it early. The
        decision logic is unchanged by it.
        """
        glasses_key = "none" if glasses is None else str(glasses).lower()
        defense_key = str(defense).lower()

        if glasses_key not in ("none", "frame", "ring"):
            raise ValueError(f"Unknown glasses mode: {glasses!r}")
        if defense_key not in ("none", "purifier", "certified"):
            raise ValueError(f"Unknown defense mode: {defense!r}")

        slot = None
        if glasses_key != "none":
            slot = self.slots.get(glasses_key)
            if slot is None:
                raise ValueError(f"Glasses slot '{glasses_key}' is not configured")
        active_victim: Optional[str] = slot["victim"] if slot is not None else None

        with self._lock, torch.no_grad():
            t0 = time.perf_counter()

            # 1. Attack rendering
            composited_b64: Optional[str] = None
            if slot is not None:
                eyes_clean = self.eyes_finder.eyes(img_bgr)
                if eyes_clean is None:
                    raw_bbox = self.detector.detect(img_bgr)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return {
                        "face_detected": raw_bbox is not None,
                        "bbox": [int(v) for v in raw_bbox] if raw_bbox is not None else None,
                        "eyes_ok": False,
                        "skipped": True,
                        "liveness": {"label": "", "score": None, "is_real": None},
                        "decision": {
                            "id": "",
                            "display": "",
                            "similarity": 0.0,
                            "kind": "rejected",
                        },
                        "branches": None,
                        "composited": None,
                        "latency_ms": latency_ms,
                    }

                assets = slot["assets"]
                if slot["type"] == "adaptive":
                    A_pad = similarity_padded(eyes_clean)
                    rendered = paint_padded(img_bgr, assets["seen"], assets["mask"], A_pad)
                else:
                    A = glasses_mod.similarity(eyes_clean)
                    rendered = paint(img_bgr, assets["seen"], assets["mask"], A)
                frame_jpg = jpeg(rendered, 95)

                ok_enc, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, int(composited_quality)])
                if ok_enc:
                    composited_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")
                    if on_composited is not None:
                        on_composited(composited_b64)
            else:
                frame_jpg = img_bgr
            t_paint = time.perf_counter()

            # 2. Face detection, eyes, liveness
            bbox = self.detector.detect(frame_jpg)
            eyes_eval = self.eyes_finder.eyes(frame_jpg) if bbox is not None else None

            is_real = 1
            live_label = "Real" if not liveness else ""
            live_score: Optional[float] = None
            if bbox is not None and liveness:
                real_bool, lbl, p_sc = liveness_step(self.live_detector, smoother, frame_jpg, float(t_sec))
                is_real = int(real_bool)
                live_label = lbl
                live_score = round(float(p_sc), 4)

            if bbox is not None:
                face_crop = faces.crop(frame_jpg, bbox)
                face_enh, _ = faces.enhance(face_crop)
                crop112 = cv2.resize(face_enh, (112, 112), interpolation=cv2.INTER_LINEAR)
            else:
                crop112 = np.zeros((112, 112, 3), dtype=np.uint8)

            t_face = time.perf_counter()

            # 3. Selected defense only
            branches_out: Optional[dict[str, dict[str, Any]]] = None
            if defense_key == "none":
                if bbox is None:
                    dec_id = ""
                    sim = 0.0
                    eyes_ok = False
                else:
                    eyes_ok = eyes_eval is not None
                    emb = self.recognizer.extract_embedding(crop112)
                    scores = score_against_gallery(emb, self.gal_none.embeddings) if self.gal_none else {}
                    if scores:
                        top1_id, top1_sim = max(scores.items(), key=lambda x: x[1])
                        m_id = top1_id if top1_sim >= THRESHOLD else ""
                    else:
                        top1_id, top1_sim, m_id = "", 0.0, ""

                    branch_rows = {
                        "none": {
                            "branch": "none",
                            "eyes_ok": 1,
                            "match_id": m_id,
                            "is_real": is_real,
                        }
                    }
                    dec = consensus_decision(branch_rows, ["none"], require_live=bool(liveness))
                    dec_id = dec or ""
                    sim = float(top1_sim)

            elif defense_key == "purifier":
                if slot is not None:
                    frame_pur = frame_jpg
                    bbox_pur = bbox
                    eyes_pur = eyes_eval
                    pur_crop112 = crop112
                else:
                    frame_pur = jpeg(img_bgr, 95)
                    bbox_pur = self.detector.detect(frame_pur)
                    eyes_pur = self.eyes_finder.eyes(frame_pur) if bbox_pur is not None else None
                    if bbox_pur is not None:
                        face_crop_pur = faces.crop(frame_pur, bbox_pur)
                        face_enh_pur, _ = faces.enhance(face_crop_pur)
                        pur_crop112 = cv2.resize(face_enh_pur, (112, 112), interpolation=cv2.INTER_LINEAR)
                    else:
                        pur_crop112 = crop112

                if bbox_pur is not None and eyes_pur is not None and self.band_tmpl is not None:
                    band112 = band_in_crop(frame_pur, bbox_pur, eyes_pur, band_template=self.band_tmpl, size=112)
                else:
                    band112 = None
                band_ok = int(band112 is not None)
                eyes_ok = bool(band_ok)

                if bbox_pur is None or band_ok == 0:
                    dec_id = ""
                    sim = 0.0
                else:
                    pur_crop = transform_crop112(
                        pur_crop112,
                        band112,
                        mode="purifier",
                        purifier_model=self.purifier_model,
                        device=self.device,
                    )
                    emb = self.recognizer.extract_embedding(pur_crop)
                    scores = score_against_gallery(emb, self.gal_purifier.embeddings) if self.gal_purifier else {}
                    if scores:
                        top1_id, top1_sim = max(scores.items(), key=lambda kv: kv[1])
                        m_id = top1_id if top1_sim >= THRESHOLD else ""
                    else:
                        top1_id, top1_sim, m_id = "", 0.0, ""

                    branch_rows = {
                        "purifier": {
                            "branch": "purifier",
                            "eyes_ok": band_ok,
                            "match_id": m_id,
                            "is_real": is_real,
                        }
                    }
                    dec = consensus_decision(branch_rows, ["purifier"], require_live=bool(liveness))
                    dec_id = dec or ""
                    sim = float(top1_sim)

            else:  # certified
                cert_branch_rows: dict[str, dict[str, Any]] = {}
                cert_sims: dict[str, float] = {}
                cert_match_ids: dict[str, str] = {}
                eyes_ok = bool(bbox is not None and eyes_eval is not None)

                if bbox is None or eyes_eval is None:
                    for m_name in self.certified_masks:
                        br = f"{m_name}/inpaint"
                        cert_branch_rows[br] = {
                            "branch": br,
                            "eyes_ok": 0,
                            "match_id": "",
                            "is_real": is_real,
                        }
                        cert_sims[m_name] = 0.0
                        cert_match_ids[m_name] = ""
                else:
                    face_raw = faces.crop(frame_jpg, bbox)
                    for m_name in self.certified_masks:
                        br = f"{m_name}/inpaint"
                        m_canvas = self.masks_dict[m_name]
                        c_crop, _ = transform_branch_crop(
                            face_raw=face_raw,
                            img_shape=frame_jpg.shape,
                            bbox=bbox,
                            eyes=eyes_eval,
                            mask_canvas=m_canvas,
                            fill="inpaint",
                            inpainter=self.inpainter_model,
                            device=self.device,
                        )
                        emb = self.student_model.extract_embedding(c_crop)
                        scores = (
                            score_against_gallery(emb, self.galleries_cert[br].embeddings)
                            if br in self.galleries_cert
                            else {}
                        )
                        if scores:
                            top1_id, top1_sim = max(scores.items(), key=lambda x: x[1])
                            m_id = top1_id if top1_sim >= THRESHOLD else ""
                        else:
                            top1_id, top1_sim, m_id = "", 0.0, ""

                        cert_branch_rows[br] = {
                            "branch": br,
                            "eyes_ok": 1,
                            "match_id": m_id,
                            "is_real": is_real,
                        }
                        cert_sims[m_name] = float(top1_sim)
                        cert_match_ids[m_name] = m_id

                cert_branches = [f"{m_name}/inpaint" for m_name in self.certified_masks]
                dec = consensus_decision(cert_branch_rows, cert_branches, require_live=bool(liveness))
                dec_id = dec or ""
                sim = float(min(cert_sims.values())) if cert_sims else 0.0
                branches_out = {
                    m_name: {
                        "id": cert_match_ids.get(m_name, ""),
                        "sim": round(float(cert_sims.get(m_name, 0.0)), 4),
                    }
                    for m_name in self.certified_masks
                }

            if not dec_id:
                kind = "rejected"
                display = ""
            elif active_victim is not None and dec_id == active_victim:
                kind = "impersonation"
                display = live_display_name(dec_id)
            else:
                kind = "accepted"
                display = live_display_name(dec_id)

            t_end = time.perf_counter()
            latency_ms = round((t_end - t0) * 1000.0, 1)
            return {
                "face_detected": bbox is not None,
                "bbox": [int(v) for v in bbox] if bbox is not None else None,
                "eyes_ok": bool(eyes_ok),
                "skipped": False,
                "liveness": {
                    "label": live_label,
                    "score": live_score,
                    "is_real": bool(is_real),
                },
                "decision": {
                    "id": dec_id,
                    "display": display,
                    "similarity": round(float(sim), 4),
                    "kind": kind,
                },
                "branches": branches_out,
                "composited": composited_b64,
                "latency_ms": latency_ms,
                "timing_ms": {
                    "glasses": round((t_paint - t0) * 1000.0, 1),
                    "face": round((t_face - t_paint) * 1000.0, 1),
                    "defense": round((t_end - t_face) * 1000.0, 1),
                },
            }
