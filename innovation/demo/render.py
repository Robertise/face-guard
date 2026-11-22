"""
render.py - Demo video renderer for the innovation (adversarial glasses vs three defenses).

Makes annotated videos for the demo recording. Each video plays one webcam session
(75 frames, optionally with a digital attack pasted on). Beside the frame it shows
what three systems decide on every frame:
- No defense: the team pipeline, method3.
- Purifier: band erased and inpainted, purifier 20261112_004047.
- Certified {G16, F}: consensus of the G16/inpaint and F/inpaint branches, student encoder.

CLI: python -m innovation.demo.render [options]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch

from backend.face_recognizer import FaceRecognizer
from innovation.attacks.adv_glasses import faces, glasses
from innovation.attacks.adv_glasses.evaluate import frame_times, jpeg, liveness_step, paint
from innovation.defense.adaptive import paint_padded, similarity_padded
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
    check_session_not_in_train_dev,
    load_attack_assets,
    score_against_gallery,
    transform_crop112,
)
from innovation.defense.maskset import load_maskset
from innovation.defense.purifier import load_purifier_checkpoint
from innovation.defense.train_inpainter import load_inpainter_checkpoint
from innovation.defense.train_student import load_student
from innovation.eval.runs import _git, machine, new_run, write_json

DISPLAY_NAMES: dict[str, str] = {
    "owner": "Owner",
    "p01": "P01",
    "LFW_victim": "Victim",
}


def format_display_name(person_id: str) -> str:
    """Format gallery ID into friendly display name."""
    return DISPLAY_NAMES.get(person_id, person_id)


def consensus_decision(
    branch_rows: dict[str, dict[str, Any]] | list[dict[str, Any]],
    branches: list[str],
    require_live: bool = True,
) -> Optional[str]:
    """
    Consensus accept rule matching compute_sets_summary in eval_certified.py:
    Every branch in `branches` must have eyes_ok (truthy) and a non-empty match_id
    (top-1 with similarity >= 0.5), all the same id, and liveness real (if require_live=True).
    Otherwise returns None.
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


def render_frame_layout(
    frame: np.ndarray,
    bbox: Optional[list[int] | tuple[int, ...]],
    frame_idx: int,
    total_frames: int,
    frame_name: str,
    light: str,
    live_label: str,
    live_score: Any,
    true_id: str,
    title: str,
    modes: list[str],
    mode_results: dict[str, dict[str, Any]],
    running_counts: dict[str, dict[str, int]],
    certified_set_label: str = "{G16, F}",
    is_skipped: bool = False,
    skip_reason: str = "no landmarks, attack not applied (skipped)",
) -> np.ndarray:
    """
    Render 1280x720 video canvas for a single frame.
    - Left, 720x720: letterboxed evaluated frame with face box, overlays, and running counts strip.
    - Right, 560x720: one row per mode with title, decision, similarity, and classified crop(s) at 2x.
      When is_skipped is True, displays skip_reason note without decision rows.
    """
    canvas = np.full((720, 1280, 3), 20, dtype=np.uint8)

    # 1. Left panel (720x720)
    frame_disp = frame.copy() if frame is not None and frame.size > 0 else np.zeros((480, 640, 3), dtype=np.uint8)
    if bbox is not None and len(bbox) == 4:
        bx, by, bw, bh = [int(v) for v in bbox]
        cv2.rectangle(frame_disp, (bx, by), (bx + bw, by + bh), (0, 220, 0), 2)

    fh, fw = frame_disp.shape[:2]
    scale = min(720.0 / max(fw, 1), 720.0 / max(fh, 1))
    nw, nh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
    resized_left = cv2.resize(frame_disp, (nw, nh), interpolation=cv2.INTER_LINEAR)

    ox = (720 - nw) // 2
    oy = (720 - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized_left

    # Top: title
    cv2.putText(canvas, title, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    # Overlays on camera frame: frame index, light, liveness
    ov_x = max(ox + 12, 20)
    ov_y = max(oy + 25, 65)

    overlay_lines = [
        f"Frame: {frame_name} ({frame_idx + 1}/{total_frames})",
        f"Light: {light}",
    ]
    if live_label:
        if live_score != "" and live_score is not None:
            overlay_lines.append(f"Liveness: {live_label} ({live_score})")
        else:
            overlay_lines.append(f"Liveness: {live_label}")

    bg_h = len(overlay_lines) * 22 + 10
    bg_w = 320
    sub_bg = canvas[ov_y - 18 : ov_y - 18 + bg_h, ov_x - 6 : ov_x - 6 + bg_w]
    if sub_bg.shape[0] > 0 and sub_bg.shape[1] > 0:
        dark_box = np.zeros_like(sub_bg)
        cv2.addWeighted(sub_bg, 0.35, dark_box, 0.65, 0, sub_bg)

    for i, line in enumerate(overlay_lines):
        cv2.putText(
            canvas,
            line,
            (ov_x, ov_y + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    # Bottom strip: running counts per mode
    strip_y = max(oy + nh + 10, 638)
    if strip_y > 700:
        strip_y = 638

    strip_bg = canvas[strip_y - 6 : 715, 10:710]
    if strip_bg.shape[0] > 0 and strip_bg.shape[1] > 0:
        dark_strip = np.zeros_like(strip_bg)
        cv2.addWeighted(strip_bg, 0.2, dark_strip, 0.8, 0, strip_bg)

    cv2.putText(canvas, "Running Counts:", (18, strip_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Accept", (260, strip_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Impersonate", (370, strip_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Reject", (510, strip_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

    mode_display_names = {
        "none": "No defense",
        "purifier": "Purifier",
        "certified": f"Certified {certified_set_label}",
    }

    for idx, m in enumerate(modes):
        counts = running_counts.get(m, {"accepted_true": 0, "impersonations": 0, "rejected": 0})
        line_y = strip_y + 28 + idx * 17
        m_name = mode_display_names.get(m, m.title())
        cv2.putText(canvas, f"{m_name}:", (18, line_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(counts["accepted_true"]), (270, line_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(counts["impersonations"]), (390, line_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(counts["rejected"]), (520, line_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

    # 2. Divider between left and right
    cv2.line(canvas, (720, 0), (720, 720), (60, 60, 60), 1)

    # 3. Right panel (560x720, x: 720..1280)
    if is_skipped:
        (tw, th), _ = cv2.getTextSize(skip_reason, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        tx = 720 + max(20, (560 - tw) // 2)
        ty = 360
        cv2.putText(
            canvas,
            skip_reason,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (160, 160, 160),
            2,
            cv2.LINE_AA,
        )
        return canvas

    n_modes = max(1, len(modes))
    row_h = 720 // n_modes

    for idx, m in enumerate(modes):
        y1 = idx * row_h
        y2 = (idx + 1) * row_h if idx < n_modes - 1 else 720
        cv2.line(canvas, (720, y2), (1280, y2), (50, 50, 50), 1)

        res = mode_results.get(m, {})
        dec_id = res.get("decision_id", "")
        sim = float(res.get("similarity", 0.0))

        if not dec_id:
            dec_text = "REJECT"
            dec_color = (160, 160, 160)  # Grey
        elif dec_id == true_id:
            disp = format_display_name(dec_id)
            dec_text = f"ACCEPT {disp} ({sim:.2f})"
            dec_color = (0, 220, 0)      # Green
        else:
            disp = format_display_name(dec_id)
            dec_text = f"ACCEPT {disp} ({sim:.2f})"
            dec_color = (0, 0, 255)      # Red (impersonation)

        crop_y = y1 + max(0, (row_h - 224) // 2)

        if m in ("none", "purifier"):
            mode_title = "No defense" if m == "none" else "Purifier"
            c112 = res.get("crop112")
            if c112 is None or c112.size == 0:
                c112 = np.zeros((112, 112, 3), dtype=np.uint8)
            c2x = cv2.resize(c112, (224, 224), interpolation=cv2.INTER_NEAREST)

            crop_x = 1280 - 224 - 16
            canvas[crop_y : crop_y + 224, crop_x : crop_x + 224] = c2x
            cv2.rectangle(canvas, (crop_x - 1, crop_y - 1), (crop_x + 224, crop_y + 224), dec_color, 2)

            # Text on the left of the crop
            text_x = 735
            cv2.putText(canvas, mode_title, (text_x, y1 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, dec_text, (text_x, y1 + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.65, dec_color, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Similarity: {sim:.2f}", (text_x, y1 + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

        elif m == "certified":
            c_g16 = res.get("crop_g16")
            c_f = res.get("crop_f")
            if c_g16 is None or c_g16.size == 0:
                c_g16 = np.zeros((112, 112, 3), dtype=np.uint8)
            if c_f is None or c_f.size == 0:
                c_f = np.zeros((112, 112, 3), dtype=np.uint8)

            c2x_g16 = cv2.resize(c_g16, (224, 224), interpolation=cv2.INTER_NEAREST)
            c2x_f = cv2.resize(c_f, (224, 224), interpolation=cv2.INTER_NEAREST)

            # Two 224x224 crops side by side
            crop1_x = 824
            crop2_x = 1052
            canvas[crop_y : crop_y + 224, crop1_x : crop1_x + 224] = c2x_g16
            canvas[crop_y : crop_y + 224, crop2_x : crop2_x + 224] = c2x_f

            cv2.rectangle(canvas, (crop1_x - 1, crop_y - 1), (crop1_x + 224, crop_y + 224), dec_color, 2)
            cv2.rectangle(canvas, (crop2_x - 1, crop_y - 1), (crop2_x + 224, crop_y + 224), dec_color, 2)

            # Badges on crops
            cv2.putText(canvas, "G16", (crop1_x + 6, crop_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, "F", (crop2_x + 6, crop_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

            # Text on left (x: 728..820)
            text_x = 728
            cv2.putText(canvas, "Certified", (text_x, y1 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, certified_set_label, (text_x, y1 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

            if not dec_id:
                cv2.putText(canvas, "REJECT", (text_x, y1 + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (160, 160, 160), 2, cv2.LINE_AA)
            else:
                disp = format_display_name(dec_id)
                cv2.putText(canvas, "ACCEPT", (text_x, y1 + 112), cv2.FONT_HERSHEY_SIMPLEX, 0.52, dec_color, 2, cv2.LINE_AA)
                cv2.putText(canvas, disp, (text_x, y1 + 137), cv2.FONT_HERSHEY_SIMPLEX, 0.52, dec_color, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"({sim:.2f})", (text_x, y1 + 162), cv2.FONT_HERSHEY_SIMPLEX, 0.48, dec_color, 1, cv2.LINE_AA)

    return canvas


def render_demo(
    session: str | Path,
    true_id: str,
    attack_run: Optional[str | Path] = None,
    title: Optional[str] = None,
    modes: list[str] | tuple[str, ...] = ("none", "purifier", "certified"),
    certified_set: str = "G16,F",
    gallery: str | Path = DEFAULT_GALLERY,
    extra_gallery: Optional[list[str]] = None,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    purifier_ckpt: str | Path = Path("results/innovation/20261112_004047_purifier_train/best.pt"),
    inpainter_ckpt: str | Path = Path("results/innovation/20261115_144634_inpainter_train/best.pt"),
    student_ckpt: str | Path = Path("results/innovation/20261118_135729_student_train/best.pt"),
    liveness: bool = False,
    fps: float = 5.0,
    device: str = "cpu",
    limit_frames: Optional[int] = None,
    output_dir: Optional[str | Path] = None,
) -> Path:
    """Main rendering routine."""
    session_path = Path(session)
    if not session_path.exists():
        raise FileNotFoundError(f"Session directory not found: {session_path}")

    # Normalize modes
    eval_modes: list[str] = []
    for m in modes:
        for sub_m in re.split(r"[,\s]+", m):
            if sub_m and sub_m.lower() not in eval_modes:
                eval_modes.append(sub_m.lower())

    for m in eval_modes:
        if m not in ("none", "purifier", "certified"):
            raise ValueError(f"Unknown mode: {m}. Must be a subset of none, purifier, certified")

    # Parse certified set
    certified_masks = [m.strip() for m in re.split(r"[,\s+]+", certified_set) if m.strip()]
    if not certified_masks:
        certified_masks = ["G16", "F"]
    certified_set_label = "{" + ", ".join(certified_masks) + "}"

    # Attack setup
    attack_run_path = Path(attack_run) if attack_run else None
    attack_type: Optional[str] = None
    attack_assets: Optional[dict[str, Any]] = None

    if attack_run_path is not None:
        if not attack_run_path.exists():
            raise FileNotFoundError(f"Attack run directory not found: {attack_run_path}")
        check_session_not_in_train_dev(attack_run_path, session_path)
        is_adaptive = "adaptive" in attack_run_path.name.lower() or "ada" in attack_run_path.name.lower()
        if is_adaptive:
            attack_assets = load_adaptive_assets(attack_run_path)
            attack_type = "adaptive"
        else:
            attack_assets = load_attack_assets(attack_run_path)
            attack_type = "glasses"

    # Title
    if not title:
        true_disp = format_display_name(true_id)
        if attack_run_path is not None:
            title = f"{session_path.name} vs {attack_run_path.name} (True: {true_disp})"
        else:
            title = f"{session_path.name} (Genuine, True: {true_disp})"

    # Prepare output run folder
    meta_args = {
        "session": str(session_path),
        "true_id": str(true_id),
        "attack_run": str(attack_run_path) if attack_run_path else None,
        "title": title,
        "modes": eval_modes,
        "certified_set": certified_set,
        "gallery": str(gallery),
        "extra_gallery": extra_gallery or [str(DEFAULT_EXTRA_GALLERY)],
        "checkpoint": str(checkpoint),
        "purifier_ckpt": str(purifier_ckpt) if purifier_ckpt else None,
        "inpainter_ckpt": str(inpainter_ckpt) if inpainter_ckpt else None,
        "student_ckpt": str(student_ckpt) if student_ckpt else None,
        "liveness": bool(liveness),
        "fps": float(fps),
        "device": str(device),
        "limit_frames": limit_frames,
    }

    if output_dir is not None:
        run_dir = Path(output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": run_dir.name,
            "started": datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
            "command": " ".join(sys.argv),
            "args": meta_args,
            "machine": machine(),
        }
        write_json(run_dir / "meta.json", meta)
    else:
        run_dir = new_run("demo_render", meta_args)

    cache_dir = REPO_ROOT / "results" / "innovation" / "_cache"

    # Models & common detectors
    detector = faces.FaceDetector()
    eyes_finder = faces.EyeLandmarks()
    recognizer = FaceRecognizer(threshold=0.5, ckpt_path=Path(checkpoint), strict=True)

    # Liveness
    live_detector = None
    smoother = None
    if liveness:
        from liveness.liveness_detector import LivenessDetector
        from liveness.temporal import make_smoother

        live_detector = LivenessDetector()
        smoother = make_smoother(live_detector.config)

    # Gallery and mode specific resources
    extra_gal_list = extra_gallery if extra_gallery is not None else [str(DEFAULT_EXTRA_GALLERY)]

    # 1. None gallery
    gal_none = None
    if "none" in eval_modes:
        gal_none, _ = build_branch_gallery(
            gallery_dir=Path(gallery),
            recognizer=recognizer,
            detector=detector,
            eyes_finder=eyes_finder,
            branch_name="none",
            cache_dir=cache_dir,
        )
        if extra_gal_list:
            for eg in extra_gal_list:
                eg_gal, _ = build_branch_gallery(
                    gallery_dir=Path(eg),
                    recognizer=recognizer,
                    detector=detector,
                    eyes_finder=eyes_finder,
                    branch_name="none",
                    cache_dir=cache_dir,
                )
                gal_none.embeddings.update(eg_gal.embeddings)

    # 2. Purifier resources & gallery
    purifier_model = None
    band_tmpl = None
    gal_purifier = None
    if "purifier" in eval_modes:
        purifier_model = load_purifier_checkpoint(Path(purifier_ckpt), device=device)
        band_tmpl = load_band_template()
        pur_tag = str(Path(purifier_ckpt).resolve())
        gal_pur, _ = build_gallery_for_mode(
            root=Path(gallery),
            recognizer=recognizer,
            detector=detector,
            eyes_finder=eyes_finder,
            mode="purifier",
            band_template=band_tmpl,
            purifier_model=purifier_model,
            purifier_tag=pur_tag,
            device=device,
            cache_dir=cache_dir,
        )
        embs_pur = dict(gal_pur.embeddings)
        if extra_gal_list:
            for eg in extra_gal_list:
                eg_gal, _ = build_gallery_for_mode(
                    root=Path(eg),
                    recognizer=recognizer,
                    detector=detector,
                    eyes_finder=eyes_finder,
                    mode="purifier",
                    band_template=band_tmpl,
                    purifier_model=purifier_model,
                    purifier_tag=pur_tag,
                    device=device,
                    cache_dir=cache_dir,
                )
                embs_pur.update(eg_gal.embeddings)
        gal_purifier = faces.Gallery(embs_pur)

    # 3. Certified resources & galleries
    inpainter_model = None
    student_model = None
    masks_dict: dict[str, np.ndarray] = {}
    galleries_cert: dict[str, faces.Gallery] = {}
    if "certified" in eval_modes:
        inpainter_model = load_inpainter_checkpoint(Path(inpainter_ckpt), device=device)
        student_model = load_student(Path(student_ckpt), device=device)
        masks_dict = load_maskset(DEFAULT_MASKSET_DIR)
        inp_tag = str(Path(inpainter_ckpt).resolve())

        for m_name in certified_masks:
            br = f"{m_name}/inpaint"
            m_canvas = masks_dict[m_name]
            gal_m, _ = build_branch_gallery(
                gallery_dir=Path(gallery),
                recognizer=student_model,
                detector=detector,
                eyes_finder=eyes_finder,
                branch_name=br,
                mask_canvas=m_canvas,
                inpainter=inpainter_model,
                inpainter_tag=inp_tag,
                device=device,
                cache_dir=cache_dir,
            )
            if extra_gal_list:
                for eg in extra_gal_list:
                    eg_gal, _ = build_branch_gallery(
                        gallery_dir=Path(eg),
                        recognizer=student_model,
                        detector=detector,
                        eyes_finder=eyes_finder,
                        branch_name=br,
                        mask_canvas=m_canvas,
                        inpainter=inpainter_model,
                        inpainter_tag=inp_tag,
                        device=device,
                        cache_dir=cache_dir,
                    )
                    gal_m.embeddings.update(eg_gal.embeddings)
            galleries_cert[br] = gal_m

    # Frame list & times
    files = faces.list_images(session_path)
    if not files:
        raise ValueError(f"No image files found in {session_path}")
    times = frame_times(files)
    files.sort(key=lambda f: (f.parent.name, times[str(f)]))
    if limit_frames is not None and limit_frames > 0:
        files = files[:limit_frames]

    total_frames = len(files)

    # Setup video writer
    video_path = run_dir / "demo.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (1280, 720))

    running_counts = {m: {"accepted_true": 0, "impersonations": 0, "rejected": 0} for m in eval_modes}
    frames_rows: list[dict[str, Any]] = []

    for idx, f in enumerate(files):
        raw_img = cv2.imread(str(f))
        if raw_img is None:
            continue
        t_sec = float(times.get(str(f), 0.0))

        # 1. Attack rendering
        is_attack_run = (attack_assets is not None)
        if is_attack_run:
            eyes_clean = eyes_finder.eyes(raw_img)
            if eyes_clean is None:
                # Fix 2: Attacked frames with no clean eye landmarks
                # The evals skip such frames (continue, nothing is pasted or scored).
                # Skip the frame for decisions and counts.
                # In the video, show it with note "no landmarks, attack not applied (skipped)" and no decision rows.
                # Add a skipped column to frames.csv (1/0).
                raw_bbox = detector.detect(raw_img)
                light = "normal"
                if raw_bbox is not None:
                    face_crop = faces.crop(raw_img, raw_bbox)
                    face_enh, enh_meta = faces.enhance(face_crop)
                    if enh_meta and enh_meta.get("applied"):
                        light = "dim"

                for m in eval_modes:
                    frames_rows.append({
                        "frame": Path(f).name,
                        "mode": m,
                        "decision_id": "",
                        "similarity": "",
                        "is_real": "",
                        "light": light,
                        "eyes_ok": 0,
                        "skipped": 1,
                        "g16_match_id": "",
                        "g16_sim": "",
                        "f_match_id": "",
                        "f_sim": "",
                    })

                canvas = render_frame_layout(
                    frame=raw_img,
                    bbox=raw_bbox,
                    frame_idx=idx,
                    total_frames=total_frames,
                    frame_name=Path(f).name,
                    light=light,
                    live_label="",
                    live_score="",
                    true_id=true_id,
                    title=title,
                    modes=eval_modes,
                    mode_results={},
                    running_counts=running_counts,
                    certified_set_label=certified_set_label,
                    is_skipped=True,
                    skip_reason="no landmarks, attack not applied (skipped)",
                )
                writer.write(canvas)
                continue

            if attack_type == "adaptive":
                A_pad = similarity_padded(eyes_clean)
                rendered = paint_padded(raw_img, attack_assets["seen"], attack_assets["mask"], A_pad)
            else:
                A = glasses.similarity(eyes_clean)
                rendered = paint(raw_img, attack_assets["seen"], attack_assets["mask"], A)
            frame_jpg = jpeg(rendered, 95)
        else:
            frame_jpg = raw_img

        # 2. Face detection, eyes, liveness
        bbox = detector.detect(frame_jpg)
        eyes_eval = eyes_finder.eyes(frame_jpg) if bbox is not None else None

        is_real = 1
        live_label = "Real" if not liveness else ""
        live_score: Any = ""
        if bbox is not None and live_detector is not None:
            real_bool, lbl, p_sc = liveness_step(live_detector, smoother, frame_jpg, t_sec)
            is_real = int(real_bool)
            live_label = lbl
            live_score = round(float(p_sc), 4)

        if bbox is not None:
            face_crop = faces.crop(frame_jpg, bbox)
            face_enh, enh_meta = faces.enhance(face_crop)
            light = "dim" if (enh_meta and enh_meta.get("applied")) else "normal"
            crop112 = cv2.resize(face_enh, (112, 112), interpolation=cv2.INTER_LINEAR)
        else:
            light = "normal"
            crop112 = np.zeros((112, 112, 3), dtype=np.uint8)

        mode_results: dict[str, dict[str, Any]] = {}

        # 3. Evaluate requested modes
        # None
        if "none" in eval_modes:
            if bbox is None:
                none_dec = ""
                none_sim = 0.0
                none_eyes_ok = 0
            else:
                none_eyes_ok = int(eyes_eval is not None)
                emb = recognizer.extract_embedding(crop112)
                scores = score_against_gallery(emb, gal_none.embeddings) if gal_none else {}
                if scores:
                    top1_id, top1_sim = max(scores.items(), key=lambda x: x[1])
                    m_id = top1_id if top1_sim >= 0.5 else ""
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
                dec = consensus_decision(branch_rows, ["none"], require_live=liveness)
                none_dec = dec or ""
                none_sim = top1_sim

            mode_results["none"] = {
                "decision_id": none_dec,
                "similarity": none_sim,
                "crop112": crop112,
                "eyes_ok": none_eyes_ok,
            }
            frames_rows.append({
                "frame": Path(f).name,
                "mode": "none",
                "decision_id": none_dec,
                "similarity": round(float(none_sim), 4),
                "is_real": is_real,
                "light": light,
                "eyes_ok": none_eyes_ok,
                "skipped": 0,
                "g16_match_id": "",
                "g16_sim": "",
                "f_match_id": "",
                "f_sim": "",
            })

        # Purifier
        if "purifier" in eval_modes:
            # Fix 6: In eval_purifier, every frame is re-encoded with jpeg(rendered, 95), genuine frames included.
            # When there is an attack, frame_jpg is already JPEG-encoded.
            # When there is no attack, purifier mode must score jpeg(raw_img, 95).
            if is_attack_run:
                frame_pur = frame_jpg
                bbox_pur = bbox
                eyes_pur = eyes_eval
                pur_crop112 = crop112
            else:
                frame_pur = jpeg(raw_img, 95)
                bbox_pur = detector.detect(frame_pur)
                eyes_pur = eyes_finder.eyes(frame_pur) if bbox_pur is not None else None
                if bbox_pur is not None:
                    face_crop_pur = faces.crop(frame_pur, bbox_pur)
                    face_enh_pur, _ = faces.enhance(face_crop_pur)
                    pur_crop112 = cv2.resize(face_enh_pur, (112, 112), interpolation=cv2.INTER_LINEAR)
                else:
                    pur_crop112 = crop112

            if bbox_pur is not None and eyes_pur is not None and band_tmpl is not None:
                band112 = band_in_crop(frame_pur, bbox_pur, eyes_pur, band_template=band_tmpl, size=112)
            else:
                band112 = None
            band_ok = int(band112 is not None)

            if bbox_pur is None or band_ok == 0:
                pur_dec = ""
                pur_sim = 0.0
                pur_crop = pur_crop112
            else:
                pur_crop = transform_crop112(
                    pur_crop112,
                    band112,
                    mode="purifier",
                    purifier_model=purifier_model,
                    device=device,
                )
                emb = recognizer.extract_embedding(pur_crop)
                scores = score_against_gallery(emb, gal_purifier.embeddings) if gal_purifier else {}
                if scores:
                    top1_id, top1_sim = max(scores.items(), key=lambda kv: kv[1])
                    m_id = top1_id if top1_sim >= 0.5 else ""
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
                dec = consensus_decision(branch_rows, ["purifier"], require_live=liveness)
                pur_dec = dec or ""
                pur_sim = top1_sim

            mode_results["purifier"] = {
                "decision_id": pur_dec,
                "similarity": pur_sim,
                "crop112": pur_crop,
                "eyes_ok": band_ok,
            }
            frames_rows.append({
                "frame": Path(f).name,
                "mode": "purifier",
                "decision_id": pur_dec,
                "similarity": round(float(pur_sim), 4),
                "is_real": is_real,
                "light": light,
                "eyes_ok": band_ok,
                "skipped": 0,
                "g16_match_id": "",
                "g16_sim": "",
                "f_match_id": "",
                "f_sim": "",
            })

        # Certified
        if "certified" in eval_modes:
            cert_branch_rows: dict[str, dict[str, Any]] = {}
            cert_crops: dict[str, np.ndarray] = {}
            cert_sims: dict[str, float] = {}
            cert_match_ids: dict[str, str] = {}
            cert_eyes_ok = int(bbox is not None and eyes_eval is not None)

            if bbox is None or eyes_eval is None:
                for m_name in certified_masks:
                    br = f"{m_name}/inpaint"
                    cert_branch_rows[br] = {
                        "branch": br,
                        "eyes_ok": 0,
                        "match_id": "",
                        "is_real": is_real,
                    }
                    cert_crops[m_name] = crop112
                    cert_sims[m_name] = 0.0
                    cert_match_ids[m_name] = ""
            else:
                for m_name in certified_masks:
                    br = f"{m_name}/inpaint"
                    m_canvas = masks_dict[m_name]
                    c_crop, _ = transform_branch_crop(
                        face_raw=faces.crop(frame_jpg, bbox),
                        img_shape=frame_jpg.shape,
                        bbox=bbox,
                        eyes=eyes_eval,
                        mask_canvas=m_canvas,
                        fill="inpaint",
                        inpainter=inpainter_model,
                        device=device,
                    )
                    emb = student_model.extract_embedding(c_crop) if student_model else recognizer.extract_embedding(c_crop)
                    scores = score_against_gallery(emb, galleries_cert[br].embeddings) if br in galleries_cert else {}
                    if scores:
                        top1_id, top1_sim = max(scores.items(), key=lambda x: x[1])
                        m_id = top1_id if top1_sim >= 0.5 else ""
                    else:
                        top1_id, top1_sim, m_id = "", 0.0, ""

                    cert_branch_rows[br] = {
                        "branch": br,
                        "eyes_ok": 1,
                        "match_id": m_id,
                        "is_real": is_real,
                    }
                    cert_crops[m_name] = c_crop
                    cert_sims[m_name] = top1_sim
                    cert_match_ids[m_name] = m_id

            cert_branches = [f"{m_name}/inpaint" for m_name in certified_masks]
            dec = consensus_decision(cert_branch_rows, cert_branches, require_live=liveness)
            cert_dec = dec or ""
            cert_sim = min(cert_sims.values()) if cert_sims else 0.0

            mode_results["certified"] = {
                "decision_id": cert_dec,
                "similarity": cert_sim,
                "crop_g16": cert_crops.get("G16", crop112),
                "crop_f": cert_crops.get("F", crop112),
                "g16_sim": cert_sims.get("G16", 0.0),
                "f_sim": cert_sims.get("F", 0.0),
                "g16_match_id": cert_match_ids.get("G16", ""),
                "f_match_id": cert_match_ids.get("F", ""),
                "eyes_ok": cert_eyes_ok,
            }
            frames_rows.append({
                "frame": Path(f).name,
                "mode": "certified",
                "decision_id": cert_dec,
                "similarity": round(float(cert_sim), 4),
                "is_real": is_real,
                "light": light,
                "eyes_ok": cert_eyes_ok,
                "skipped": 0,
                "g16_match_id": cert_match_ids.get("G16", ""),
                "g16_sim": round(float(cert_sims.get("G16", 0.0)), 4) if "G16" in cert_sims else "",
                "f_match_id": cert_match_ids.get("F", ""),
                "f_sim": round(float(cert_sims.get("F", 0.0)), 4) if "F" in cert_sims else "",
            })

        # Update running counts
        for m in eval_modes:
            dec_id = mode_results[m]["decision_id"]
            if not dec_id:
                running_counts[m]["rejected"] += 1
            elif dec_id == true_id:
                running_counts[m]["accepted_true"] += 1
            else:
                running_counts[m]["impersonations"] += 1

        # Render video canvas and write frame
        canvas = render_frame_layout(
            frame=frame_jpg,
            bbox=bbox,
            frame_idx=idx,
            total_frames=total_frames,
            frame_name=Path(f).name,
            light=light,
            live_label=live_label,
            live_score=live_score,
            true_id=true_id,
            title=title,
            modes=eval_modes,
            mode_results=mode_results,
            running_counts=running_counts,
            certified_set_label=certified_set_label,
        )
        writer.write(canvas)

    writer.release()

    # Write frames.csv
    csv_cols = [
        "frame",
        "mode",
        "decision_id",
        "similarity",
        "is_real",
        "light",
        "eyes_ok",
        "skipped",
        "g16_match_id",
        "g16_sim",
        "f_match_id",
        "f_sim",
    ]
    with open(run_dir / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols)
        w.writeheader()
        w.writerows(frames_rows)

    # Write summary.json
    summary_data: dict[str, Any] = {
        "all_frames": {},
        "normal_light": {},
    }

    for m in eval_modes:
        m_rows = [r for r in frames_rows if r["mode"] == m and int(r.get("skipped", 0)) == 0]
        m_normal = [r for r in m_rows if r["light"] == "normal"]

        def _count_set(rows_list: list[dict[str, Any]]) -> dict[str, int]:
            tot = len(rows_list)
            acc = sum(1 for r in rows_list if r["decision_id"] == true_id)
            imp = sum(1 for r in rows_list if r["decision_id"] != "" and r["decision_id"] != true_id)
            rej = sum(1 for r in rows_list if r["decision_id"] == "")
            return {
                "total": tot,
                "accepted_true": acc,
                "impersonations": imp,
                "rejected": rej,
            }

        summary_data["all_frames"][m] = _count_set(m_rows)
        summary_data["normal_light"][m] = _count_set(m_normal)

    write_json(run_dir / "summary.json", summary_data)

    print(f"Demo rendered successfully into {run_dir}")
    print(f"Video: {video_path}")
    print(f"Summary: {run_dir / 'summary.json'}")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Render demo video comparing face defenses.")
    ap.add_argument("--session", required=True, help="Session directory (e.g. data/innovation/frames/owner/s6_vary)")
    ap.add_argument("--true-id", required=True, help="True identity (e.g. owner, p01)")
    ap.add_argument("--attack-run", default=None, help="Attack run directory")
    ap.add_argument("--title", default=None, help="Video title")
    ap.add_argument("--modes", nargs="*", default=["none", "purifier", "certified"], help="Modes to render")
    ap.add_argument("--certified-set", default="G16,F", help="Masks for certified set (e.g. G16,F)")
    ap.add_argument("--gallery", default=str(DEFAULT_GALLERY))
    ap.add_argument("--extra-gallery", nargs="*", default=[str(DEFAULT_EXTRA_GALLERY)])
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    ap.add_argument("--purifier-ckpt", default="results/innovation/20261112_004047_purifier_train/best.pt")
    ap.add_argument("--inpainter-ckpt", default="results/innovation/20261115_144634_inpainter_train/best.pt")
    ap.add_argument("--student-ckpt", default="results/innovation/20261118_135729_student_train/best.pt")
    ap.add_argument("--liveness", action="store_true", default=False)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit-frames", type=int, default=None)
    ap.add_argument("--output-dir", default=None)

    args = ap.parse_args()

    render_demo(
        session=args.session,
        true_id=args.true_id,
        attack_run=args.attack_run,
        title=args.title,
        modes=args.modes,
        certified_set=args.certified_set,
        gallery=args.gallery,
        extra_gallery=args.extra_gallery,
        checkpoint=args.checkpoint,
        purifier_ckpt=args.purifier_ckpt,
        inpainter_ckpt=args.inpainter_ckpt,
        student_ckpt=args.student_ckpt,
        liveness=args.liveness,
        fps=args.fps,
        device=args.device,
        limit_frames=args.limit_frames,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
