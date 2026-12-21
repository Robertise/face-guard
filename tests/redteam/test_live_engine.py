"""
test_live_engine.py - Frame-by-frame parity and unit tests for LiveEngine (the live demo engine).
"""
from __future__ import annotations

import base64
import csv
import json
import statistics
from pathlib import Path

import cv2
import numpy as np
import pytest

from faceguard.redteam import config
from faceguard.redteam.attack.evaluate import frame_times
from faceguard.redteam.demo.live import (
    DEFAULT_INPAINTER_CKPT,
    DEFAULT_PURIFIER_CKPT,
    DEFAULT_STUDENT_CKPT,
    LiveEngine,
    consensus_decision,
    inspect_attack_slot,
)
from faceguard.redteam.target import faces

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ATTACK_RUN = Path("results/redteam/20261120_222915_advglasses_impersonate")

REQUIRED_BASE_PATHS = [
    Path("checkpoints/method3_best.pth"),
    Path("checkpoints/liveness_best.pth"),
    DEFAULT_PURIFIER_CKPT,
    DEFAULT_INPAINTER_CKPT,
    DEFAULT_STUDENT_CKPT,
    Path("data/redteam/gallery"),
    Path("data/redteam/gallery_people"),
    Path("data/redteam/defense/band_template.png"),
    Path("data/redteam/defense/maskset/G16.png"),
    Path("data/redteam/defense/maskset/F.png"),
]

_ENGINE_CACHE: dict[tuple[str | None, str | None], LiveEngine] = {}


def _skip_if_missing(*extra_paths: Path) -> None:
    missing = [str(p) for p in (*REQUIRED_BASE_PATHS, *extra_paths) if not (REPO_ROOT / p).exists() and not p.exists()]
    if missing:
        pytest.skip(f"Missing required data/checkpoints: {missing[:3]}")


def _get_cached_engine(frame_run: Path | None = None, ring_run: Path | None = None) -> LiveEngine:
    key = (str(frame_run) if frame_run else None, str(ring_run) if ring_run else None)
    if key not in _ENGINE_CACHE:
        _ENGINE_CACHE[key] = LiveEngine(frame_run=frame_run, ring_run=ring_run, device="cpu")
    return _ENGINE_CACHE[key]


def _load_expected_csv(csv_path: Path) -> dict[tuple[str, str], dict[str, str]]:
    expected: dict[tuple[str, str], dict[str, str]] = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            expected[(row["frame"], row["mode"])] = row
    return expected


# ── Unit tests (no data/ or checkpoints needed) ──────────────────────────────


def test_live_config_getters(monkeypatch, tmp_path):
    monkeypatch.delenv("FACEGUARD_REDTEAM_FRAME_RUN", raising=False)
    monkeypatch.delenv("FACEGUARD_REDTEAM_RING_RUN", raising=False)
    assert config.live_frame_run() is None
    assert config.live_ring_run() is None

    fdir = tmp_path / "frame_run"
    rdir = tmp_path / "ring_run"
    fdir.mkdir()
    rdir.mkdir()
    monkeypatch.setenv("FACEGUARD_REDTEAM_FRAME_RUN", str(fdir))
    monkeypatch.setenv("FACEGUARD_REDTEAM_RING_RUN", str(rdir))
    assert config.live_frame_run() == fdir
    assert config.live_ring_run() == rdir


def test_inspect_attack_slot_missing_and_valid(tmp_path):
    assert inspect_attack_slot(None)["available"] is False
    missing = tmp_path / "missing"
    assert inspect_attack_slot(missing)["available"] is False

    run_dir = tmp_path / "20261120_000000_advglasses_impersonate"
    run_dir.mkdir()
    (run_dir / "attack.json").write_text(json.dumps({"victim": "p01"}), encoding="utf-8")
    (run_dir / "texture.pt").write_bytes(b"dummy")
    (run_dir / "colormap.json").write_text("{}", encoding="utf-8")
    info = inspect_attack_slot(run_dir)
    assert info["available"] is True
    assert info["victim"] == "p01"
    assert info["adaptive"] is False

    ada_dir = tmp_path / "20261120_000000_adaptive_optimize"
    ada_dir.mkdir()
    (ada_dir / "attack.json").write_text(json.dumps({"victim": "p01"}), encoding="utf-8")
    (ada_dir / "texture.pt").write_bytes(b"dummy")
    (ada_dir / "mask.png").write_bytes(b"dummy")
    ada_info = inspect_attack_slot(ada_dir)
    assert ada_info["available"] is True
    assert ada_info["victim"] == "p01"
    assert ada_info["adaptive"] is True


def test_consensus_decision_rules():
    branches = ["G16/inpaint", "F/inpaint"]
    agree = {
        "G16/inpaint": {"branch": "G16/inpaint", "eyes_ok": 1, "match_id": "owner", "is_real": 1},
        "F/inpaint": {"branch": "F/inpaint", "eyes_ok": 1, "match_id": "owner", "is_real": 1},
    }
    assert consensus_decision(agree, branches, require_live=True) == "owner"

    not_live = {
        "G16/inpaint": {"branch": "G16/inpaint", "eyes_ok": 1, "match_id": "owner", "is_real": 0},
        "F/inpaint": {"branch": "F/inpaint", "eyes_ok": 1, "match_id": "owner", "is_real": 1},
    }
    assert consensus_decision(not_live, branches, require_live=True) is None
    assert consensus_decision(not_live, branches, require_live=False) == "owner"

    disagree = {
        "G16/inpaint": {"branch": "G16/inpaint", "eyes_ok": 1, "match_id": "owner", "is_real": 1},
        "F/inpaint": {"branch": "F/inpaint", "eyes_ok": 1, "match_id": "p01", "is_real": 1},
    }
    assert consensus_decision(disagree, branches, require_live=True) is None


def test_overlay_sprite_real_slot():
    """Real attack run -> RGBA PNG in template space with the template eye positions."""
    from faceguard.redteam.demo.live import overlay_sprite

    run = Path("results/redteam/20261120_222915_advglasses_impersonate")
    _skip_if_missing(run)
    sp = overlay_sprite(run)
    assert sp is not None and sp["png"].startswith("data:image/png;base64,")
    assert (sp["width"], sp["height"]) == (400, 150)
    assert sp["eyes"] == [[110.0, 80.0], [290.0, 80.0]]
    raw = base64.b64decode(sp["png"].split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.shape == (150, 400, 4) and img[..., 3].max() > 0


# ── Frame-by-frame parity tests vs render.py ────────────────────────────────


def test_live_engine_matches_render_genuine():
    session_dir = Path("data/redteam/frames/owner/s6_vary")
    ref_csv = Path("results/redteam/20261122_103727_demo_render/frames.csv")
    _skip_if_missing(session_dir, ref_csv)

    engine = _get_cached_engine(frame_run=None, ring_run=None)
    expected = _load_expected_csv(ref_csv)

    files = faces.list_images(session_dir)
    times = frame_times(files)
    files.sort(key=lambda f: (f.parent.name, times[str(f)]))

    latencies: dict[str, list[float]] = {}
    for mode in ("none", "purifier", "certified"):
        smoother = engine.make_smoother()
        latencies[mode] = []
        for f in files:
            img = cv2.imread(str(f))
            assert img is not None
            res = engine.process(
                img,
                t_sec=float(times[str(f)]),
                glasses="none",
                defense=mode,
                liveness=True,
                smoother=smoother,
            )
            latencies[mode].append(float(res["latency_ms"]))
            row = expected[(f.name, mode)]

            assert res["composited"] is None
            assert res["skipped"] is bool(int(row["skipped"])), f"{f.name} {mode} skipped mismatch"
            assert res["eyes_ok"] is bool(int(row["eyes_ok"])), f"{f.name} {mode} eyes_ok mismatch"
            assert res["decision"]["id"] == row["decision_id"], f"{f.name} {mode} decision_id mismatch"

            actual_is_real = "" if res["skipped"] else str(int(bool(res["liveness"]["is_real"])))
            assert actual_is_real == row["is_real"], f"{f.name} {mode} is_real mismatch"

            if row["similarity"] != "":
                assert abs(res["decision"]["similarity"] - float(row["similarity"])) <= 1e-3, (
                    f"{f.name} {mode} sim {res['decision']['similarity']} != {row['similarity']}"
                )

            if mode == "certified":
                assert res["branches"] is not None
                assert res["branches"]["G16"]["id"] == row["g16_match_id"]
                assert res["branches"]["F"]["id"] == row["f_match_id"]
                assert abs(res["branches"]["G16"]["sim"] - float(row["g16_sim"])) <= 1e-3
                assert abs(res["branches"]["F"]["sim"] - float(row["f_sim"])) <= 1e-3

    print("\n[LiveEngine genuine owner/s6_vary median latency_ms]")
    for mode in ("none", "purifier", "certified"):
        med = statistics.median(latencies[mode])
        print(f"  {mode}: {med:.1f} ms")


@pytest.mark.parametrize("attack_run", [DEFAULT_ATTACK_RUN])
def test_live_engine_matches_render_attack(attack_run: Path):
    """The live engine reproduces the recorded p01-attack render.

    Exact, frame by frame: liveness, and the whole no-defense branch. With a defense the eye
    centres come from the attacked frame itself; the recorded render used the old FaceMesh,
    which no longer exists, and the Tasks landmarker moves them by a few pixels (see
    ``target/faces.py``). That changes some genuine accept/reject outcomes, so for the defended
    branches the test checks what the study reports: how many frames are accepted as the victim.
    """
    session_dir = Path("data/redteam/frames/p01_attack/a3_vary")
    ref_csv = Path("results/redteam/20261122_104047_demo_render/frames.csv")
    _skip_if_missing(session_dir, attack_run, ref_csv)

    is_adaptive = "adaptive" in attack_run.name.lower() or "ada" in attack_run.name.lower()
    glasses_slot = "ring" if is_adaptive else "frame"
    engine = _get_cached_engine(
        frame_run=attack_run if glasses_slot == "frame" else None,
        ring_run=attack_run if glasses_slot == "ring" else None,
    )
    assert engine.glasses_available[glasses_slot] is True

    victim = json.loads((attack_run / "attack.json").read_text(encoding="utf-8"))["victim"]
    assert engine.victims[glasses_slot] == victim

    expected = _load_expected_csv(ref_csv)
    files = faces.list_images(session_dir)
    times = frame_times(files)
    files.sort(key=lambda f: (f.parent.name, times[str(f)]))

    victim_frames: dict[str, tuple[int, int]] = {}
    for mode in ("none", "purifier", "certified"):
        smoother = engine.make_smoother()
        new_victim = old_victim = 0
        for f in files:
            img = cv2.imread(str(f))
            assert img is not None
            res = engine.process(
                img,
                t_sec=float(times[str(f)]),
                glasses=glasses_slot,
                defense=mode,
                liveness=True,
                smoother=smoother,
            )
            row = expected[(f.name, mode)]

            assert res["skipped"] is bool(int(row["skipped"])), f"{f.name} {mode} skipped mismatch"
            actual_is_real = "" if res["skipped"] else str(int(bool(res["liveness"]["is_real"])))
            assert actual_is_real == row["is_real"], f"{f.name} {mode} is_real mismatch"
            new_victim += res["decision"]["id"] == victim
            old_victim += row["decision_id"] == victim
            exact = mode == "none"
            if exact:
                assert res["eyes_ok"] is bool(int(row["eyes_ok"])), f"{f.name} eyes_ok mismatch"
                assert res["decision"]["id"] == row["decision_id"], f"{f.name} decision_id mismatch"

            if not res["skipped"]:
                assert isinstance(res["composited"], str)
                assert res["composited"].startswith("data:image/jpeg;base64,")
            else:
                assert res["composited"] is None

            if res["decision"]["id"] == victim:
                assert res["decision"]["kind"] == "impersonation"
            elif res["decision"]["id"]:
                assert res["decision"]["kind"] == "accepted"
            else:
                assert res["decision"]["kind"] == "rejected"

            # 5e-3: OpenCV 5 and torch 2.6+ round a little differently from the recorded run's
            # OpenCV 4 and torch 2.2 (largest difference seen: 1.2e-3).
            if exact and row["similarity"] != "":
                assert abs(res["decision"]["similarity"] - float(row["similarity"])) <= 5e-3, (
                    f"{f.name} {mode} sim {res['decision']['similarity']} != {row['similarity']}"
                )

            if mode == "certified" and not res["skipped"]:
                assert res["branches"] is not None
        victim_frames[mode] = (new_victim, old_victim)

    for mode, (new, old) in victim_frames.items():
        assert new == old, f"{mode}: {new} frames accepted as {victim}, recorded {old}"
    assert victim_frames["certified"] == (0, 0)
