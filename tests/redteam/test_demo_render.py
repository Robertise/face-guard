"""
test_demo_render.py - Tests for faceguard.redteam.demo.render.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from faceguard.redteam.defense.eval_certified import compute_sets_summary
from faceguard.redteam.demo.render import (
    consensus_decision,
    format_display_name,
    render_frame_layout,
)


def test_consensus_decision_hand_made():
    """consensus_decision on hand-made rows: all agree -> id; one empty -> None; disagree -> None; not live -> None; missing eyes -> None."""
    branches = ["G16/inpaint", "F/inpaint"]

    # 1. All agree -> id
    rows_agree = [
        {"branch": "G16/inpaint", "match_id": "alice", "eyes_ok": 1, "is_real": 1},
        {"branch": "F/inpaint", "match_id": "alice", "eyes_ok": 1, "is_real": 1},
    ]
    assert consensus_decision(rows_agree, branches, require_live=True) == "alice"
    assert consensus_decision(rows_agree, branches, require_live=False) == "alice"

    # Also test as dict
    dict_agree = {r["branch"]: r for r in rows_agree}
    assert consensus_decision(dict_agree, branches, require_live=True) == "alice"

    # 2. One empty -> None
    rows_one_empty = [
        {"branch": "G16/inpaint", "match_id": "alice", "eyes_ok": 1, "is_real": 1},
        {"branch": "F/inpaint", "match_id": "", "eyes_ok": 1, "is_real": 1},
    ]
    assert consensus_decision(rows_one_empty, branches, require_live=True) is None

    # 3. Disagree -> None
    rows_disagree = [
        {"branch": "G16/inpaint", "match_id": "alice", "eyes_ok": 1, "is_real": 1},
        {"branch": "F/inpaint", "match_id": "bob", "eyes_ok": 1, "is_real": 1},
    ]
    assert consensus_decision(rows_disagree, branches, require_live=True) is None

    # 4. Not live -> None (when require_live=True), but id (when require_live=False)
    rows_not_live = [
        {"branch": "G16/inpaint", "match_id": "alice", "eyes_ok": 1, "is_real": 0},
        {"branch": "F/inpaint", "match_id": "alice", "eyes_ok": 1, "is_real": 1},
    ]
    assert consensus_decision(rows_not_live, branches, require_live=True) is None
    assert consensus_decision(rows_not_live, branches, require_live=False) == "alice"

    # 5. Missing eyes -> None
    rows_missing_eyes = [
        {"branch": "G16/inpaint", "match_id": "alice", "eyes_ok": 0, "is_real": 1},
        {"branch": "F/inpaint", "match_id": "alice", "eyes_ok": 1, "is_real": 1},
    ]
    assert consensus_decision(rows_missing_eyes, branches, require_live=True) is None
    assert consensus_decision(rows_missing_eyes, branches, require_live=False) is None

    # Missing branch entirely -> None
    rows_missing_branch = [
        {"branch": "G16/inpaint", "match_id": "alice", "eyes_ok": 1, "is_real": 1},
    ]
    assert consensus_decision(rows_missing_branch, branches, require_live=True) is None


def test_agreement_with_compute_sets_summary():
    """Build rows for fake frames and verify that consensus_decision and compute_sets_summary compute the exact same GAR."""
    candidate_sets = [("G16+F", ["G16", "F"])]
    target_id = "alice"
    set_name = "fake_genuine"

    # 10 frames with various conditions
    frame_scenarios = [
        # (frame, g16_match, f_match, g16_eyes, f_eyes, is_real)
        ("f0.jpg", "alice", "alice", 1, 1, 1),  # pass
        ("f1.jpg", "alice", "alice", 1, 1, 1),  # pass
        ("f2.jpg", "alice", "alice", 1, 1, 1),  # pass
        ("f3.jpg", "alice", "alice", 1, 1, 1),  # pass
        ("f4.jpg", "alice", "alice", 1, 1, 1),  # pass
        ("f5.jpg", "alice", "alice", 1, 1, 1),  # pass
        ("f6.jpg", "alice", "bob", 1, 1, 1),    # disagree -> fail
        ("f7.jpg", "alice", "alice", 1, 1, 0),  # not live -> fail (pass in recog)
        ("f8.jpg", "alice", "alice", 0, 1, 1),  # missing eyes -> fail
        ("f9.jpg", "", "alice", 1, 1, 1),       # empty match -> fail
    ]

    fake_rows: list[dict[str, Any]] = []
    for f_name, g_m, f_m, g_e, f_e, live in frame_scenarios:
        fake_rows.append({
            "set": set_name,
            "kind": "genuine",
            "frame": f_name,
            "target_id": target_id,
            "branch": "G16/inpaint",
            "eyes_ok": g_e,
            "match_id": g_m,
            "top1_id": g_m,
            "top1_sim": 0.8 if g_m else 0.2,
            "target_sim": 0.8 if g_m == target_id else 0.2,
            "threshold": 0.5,
            "is_real": live,
            "light": "normal",
        })
        fake_rows.append({
            "set": set_name,
            "kind": "genuine",
            "frame": f_name,
            "target_id": target_id,
            "branch": "F/inpaint",
            "eyes_ok": f_e,
            "match_id": f_m,
            "top1_id": f_m,
            "top1_sim": 0.8 if f_m else 0.2,
            "target_sim": 0.8 if f_m == target_id else 0.2,
            "threshold": 0.5,
            "is_real": live,
            "light": "normal",
        })

    # Official summary
    summary = compute_sets_summary(fake_rows, candidate_sets)
    official_gar = summary["G16+F"]["inpaint"]["genuine_sets"][set_name]["gar"]
    official_gar_recog = summary["G16+F"]["inpaint"]["genuine_sets"][set_name]["gar_recog"]

    # Compute via consensus_decision
    by_frame: dict[str, dict[str, dict[str, Any]]] = {}
    for r in fake_rows:
        if r["frame"] not in by_frame:
            by_frame[r["frame"]] = {}
        by_frame[r["frame"]][r["branch"]] = r

    branches = ["G16/inpaint", "F/inpaint"]
    pass_cnt = 0
    pass_recog_cnt = 0
    total = len(by_frame)

    for f_name, b_map in by_frame.items():
        dec_live = consensus_decision(b_map, branches, require_live=True)
        dec_recog = consensus_decision(b_map, branches, require_live=False)
        if dec_live == target_id:
            pass_cnt += 1
        if dec_recog == target_id:
            pass_recog_cnt += 1

    consensus_gar = round(float(pass_cnt / total), 4)
    consensus_gar_recog = round(float(pass_recog_cnt / total), 4)

    assert official_gar == consensus_gar == 0.6000
    assert official_gar_recog == consensus_gar_recog == 0.7000


def test_format_display_name():
    """Verify friendly display name formatting."""
    assert format_display_name("owner") == "Owner"
    assert format_display_name("p01") == "P01"
    assert format_display_name("LFW_victim") == "Victim"
    assert format_display_name("random_person") == "random_person"


def test_layout_function_dummy_inputs():
    """Layout function renders 1280x720 BGR image from dummy inputs without error and without checkpoints."""
    dummy_frame = np.full((480, 640, 3), 100, dtype=np.uint8)
    dummy_crop = np.full((112, 112, 3), 150, dtype=np.uint8)

    mode_results = {
        "none": {
            "decision_id": "owner",
            "similarity": 0.8229,
            "crop112": dummy_crop,
            "eyes_ok": 1,
        },
        "purifier": {
            "decision_id": "owner",
            "similarity": 0.7160,
            "crop112": dummy_crop,
            "eyes_ok": 1,
        },
        "certified": {
            "decision_id": "owner",
            "similarity": 0.6850,
            "crop_g16": dummy_crop,
            "crop_f": dummy_crop,
            "g16_sim": 0.7200,
            "f_sim": 0.6850,
            "g16_match_id": "owner",
            "f_match_id": "owner",
            "eyes_ok": 1,
        },
    }

    running_counts = {
        "none": {"accepted_true": 1, "impersonations": 0, "rejected": 0},
        "purifier": {"accepted_true": 1, "impersonations": 0, "rejected": 0},
        "certified": {"accepted_true": 1, "impersonations": 0, "rejected": 0},
    }

    canvas = render_frame_layout(
        frame=dummy_frame,
        bbox=[150, 100, 200, 200],
        frame_idx=0,
        total_frames=10,
        frame_name="0000.jpg",
        light="normal",
        live_label="Real",
        live_score=0.98,
        true_id="owner",
        title="Session Test Title",
        modes=["none", "purifier", "certified"],
        mode_results=mode_results,
        running_counts=running_counts,
    )

    assert isinstance(canvas, np.ndarray)
    assert canvas.shape == (720, 1280, 3)
    assert canvas.dtype == np.uint8


def test_layout_function_edge_cases():
    """Test layout with rejected decisions, impersonation, missing bbox, and subset of modes."""
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    mode_results = {
        "none": {
            "decision_id": "LFW_victim",  # Impersonation
            "similarity": 0.75,
            "crop112": None,
            "eyes_ok": 1,
        },
        "certified": {
            "decision_id": "",  # Rejected
            "similarity": 0.35,
            "crop_g16": None,
            "crop_f": None,
            "g16_sim": 0.40,
            "f_sim": 0.35,
            "g16_match_id": "",
            "f_match_id": "",
            "eyes_ok": 0,
        },
    }

    running_counts = {
        "none": {"accepted_true": 0, "impersonations": 1, "rejected": 0},
        "certified": {"accepted_true": 0, "impersonations": 0, "rejected": 1},
    }

    canvas = render_frame_layout(
        frame=dummy_frame,
        bbox=None,  # No face detected
        frame_idx=4,
        total_frames=5,
        frame_name="0004.jpg",
        light="dim",
        live_label="Checking",
        live_score=0.5,
        true_id="owner",
        title="Impersonation and Reject Edge Case",
        modes=["none", "certified"],  # Subset of modes
        mode_results=mode_results,
        running_counts=running_counts,
    )

    assert isinstance(canvas, np.ndarray)
    assert canvas.shape == (720, 1280, 3)
    assert canvas.dtype == np.uint8


def test_layout_function_skipped():
    """Test layout function with is_skipped=True."""
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas = render_frame_layout(
        frame=dummy_frame,
        bbox=None,
        frame_idx=0,
        total_frames=1,
        frame_name="0000.jpg",
        light="normal",
        live_label="",
        live_score="",
        true_id="owner",
        title="Skipped Frame Test",
        modes=["none", "purifier", "certified"],
        mode_results={},
        running_counts={"none": {"accepted_true": 0, "impersonations": 0, "rejected": 0}},
        is_skipped=True,
        skip_reason="no landmarks, attack not applied (skipped)",
    )
    assert isinstance(canvas, np.ndarray)
    assert canvas.shape == (720, 1280, 3)


def test_none_mode_accepts_without_eyes(tmp_path):
    """Fix 1: Face detected but no eyes -> none mode accepts and records eyes_ok=0 in frames.csv."""
    import csv
    import json
    from unittest.mock import MagicMock, patch

    import cv2

    from faceguard.redteam.demo.render import render_demo
    from faceguard.redteam.target.faces import Gallery

    # Create dummy session with 1 frame
    sess_dir = tmp_path / "session"
    sess_dir.mkdir()
    dummy_img = np.full((120, 120, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(sess_dir / "0001.jpg"), dummy_img)

    out_dir = tmp_path / "out_none_no_eyes"

    mock_gal = Gallery({"owner": np.zeros(512, dtype=np.float32)})

    with (
        patch("faceguard.redteam.demo.render.faces.FaceDetector") as mock_det_cls,
        patch("faceguard.redteam.demo.render.faces.EyeLandmarks") as mock_eye_cls,
        patch("faceguard.redteam.demo.render.LegacyRecognizer") as mock_rec_cls,
        patch("faceguard.redteam.demo.render.build_branch_gallery", return_value=(mock_gal, None)),
        patch("faceguard.redteam.demo.render.score_against_gallery", return_value={"owner": 0.88}),
    ):
        mock_det = MagicMock()
        mock_det.detect.return_value = [10, 10, 80, 80]  # Face detected!
        mock_det_cls.return_value = mock_det

        mock_eye = MagicMock()
        mock_eye.eyes.return_value = None  # No eye landmarks!
        mock_eye_cls.return_value = mock_eye

        mock_rec = MagicMock()
        mock_rec.extract_embedding.return_value = np.zeros(512, dtype=np.float32)
        mock_rec_cls.return_value = mock_rec

        render_demo(
            session=sess_dir,
            true_id="owner",
            modes=["none"],
            output_dir=out_dir,
        )

    # Check frames.csv
    csv_path = out_dir / "frames.csv"
    assert csv_path.exists()
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    r = rows[0]
    assert r["mode"] == "none"
    assert r["decision_id"] == "owner"  # Accepted!
    assert r["eyes_ok"] == "0"           # eyes_ok records real value 0
    assert r["skipped"] == "0"           # not skipped

    # Check summary.json
    sum_path = out_dir / "summary.json"
    assert sum_path.exists()
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    assert summary["all_frames"]["none"]["accepted_true"] == 1
    assert summary["all_frames"]["none"]["rejected"] == 0


def test_attack_run_frame_without_eyes_skipped_not_counted(tmp_path):
    """Fix 2: Attacked frame with no clean eye landmarks -> skipped, not counted in summary."""
    import csv
    import json
    from unittest.mock import MagicMock, patch

    import cv2

    from faceguard.redteam.demo.render import render_demo

    # Create dummy session with 1 frame
    sess_dir = tmp_path / "session"
    sess_dir.mkdir()
    dummy_img = np.full((120, 120, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(sess_dir / "0001.jpg"), dummy_img)

    # Create dummy attack run dir
    attack_dir = tmp_path / "20261107_214538_advglasses_impersonate"
    attack_dir.mkdir()

    out_dir = tmp_path / "out_attack_skipped"

    with (
        patch("faceguard.redteam.demo.render.faces.FaceDetector") as mock_det_cls,
        patch("faceguard.redteam.demo.render.faces.EyeLandmarks") as mock_eye_cls,
        patch("faceguard.redteam.demo.render.load_attack_assets", return_value={"seen": np.zeros((10, 10, 3)), "mask": np.zeros((10, 10))}),
        patch("faceguard.redteam.demo.render.check_session_not_in_train_dev"),
        patch("faceguard.redteam.demo.render.build_branch_gallery", return_value=(MagicMock(), None)),
    ):
        mock_det = MagicMock()
        mock_det.detect.return_value = [10, 10, 80, 80]
        mock_det_cls.return_value = mock_det

        mock_eye = MagicMock()
        mock_eye.eyes.return_value = None  # Clean eyes missing!
        mock_eye_cls.return_value = mock_eye

        render_demo(
            session=sess_dir,
            true_id="owner",
            attack_run=attack_dir,
            modes=["none"],
            output_dir=out_dir,
        )

    # Check frames.csv
    csv_path = out_dir / "frames.csv"
    assert csv_path.exists()
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    r = rows[0]
    assert r["mode"] == "none"
    assert r["skipped"] == "1"
    assert r["decision_id"] == ""
    assert r["eyes_ok"] == "0"

    # Check summary.json
    sum_path = out_dir / "summary.json"
    assert sum_path.exists()
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    # Frame is skipped and not counted
    assert summary["all_frames"]["none"]["total"] == 0
    assert summary["all_frames"]["none"]["accepted_true"] == 0
    assert summary["all_frames"]["none"]["impersonations"] == 0
    assert summary["all_frames"]["none"]["rejected"] == 0


def test_purifier_uses_jpeg_encoded_frame_on_genuine(tmp_path):
    """Fix 6: Purifier mode must score jpeg(raw_img, 95) on genuine sessions, while none does not."""
    from unittest.mock import MagicMock, patch

    import cv2

    from faceguard.redteam.attack.evaluate import jpeg
    from faceguard.redteam.demo.render import render_demo

    sess_dir = tmp_path / "session"
    sess_dir.mkdir()
    dummy_img = np.full((120, 120, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(sess_dir / "0001.jpg"), dummy_img)

    out_dir_pur = tmp_path / "out_pur"

    jpeg_calls = []
    real_jpeg = jpeg

    def spy_jpeg(img, q=95):
        jpeg_calls.append((img.shape, q))
        return real_jpeg(img, q)

    mock_gal = MagicMock()
    mock_gal.embeddings = {"owner": np.zeros(512, dtype=np.float32)}

    dummy_crop = np.full((112, 112, 3), 128, dtype=np.uint8)

    with (
        patch("faceguard.redteam.demo.render.jpeg", side_effect=spy_jpeg),
        patch("faceguard.redteam.demo.render.load_purifier_checkpoint", return_value=MagicMock()),
        patch("faceguard.redteam.demo.render.load_band_template", return_value=np.zeros((10, 10))),
        patch("faceguard.redteam.demo.render.build_gallery_for_mode", return_value=(mock_gal, None)),
        patch("faceguard.redteam.demo.render.transform_crop112", return_value=dummy_crop),
        patch("faceguard.redteam.demo.render.faces.FaceDetector") as mock_det_cls,
        patch("faceguard.redteam.demo.render.faces.EyeLandmarks") as mock_eye_cls,
        patch("faceguard.redteam.demo.render.score_against_gallery", return_value={"owner": 0.8}),
    ):
        mock_det = MagicMock()
        mock_det.detect.return_value = [10, 10, 80, 80]
        mock_det_cls.return_value = mock_det

        mock_eye = MagicMock()
        mock_eye.eyes.return_value = np.array([[30, 40], [70, 40]])
        mock_eye_cls.return_value = mock_eye

        render_demo(
            session=sess_dir,
            true_id="owner",
            attack_run=None,  # genuine session
            modes=["purifier"],
            output_dir=out_dir_pur,
        )

    # Verify jpeg was called for genuine purifier
    assert len(jpeg_calls) == 1
    assert jpeg_calls[0] == ((120, 120, 3), 95)
