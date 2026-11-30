"""
test_live_engine.py - Frame-by-frame parity, unit, and WS smoke tests for LiveEngine and live_api.
"""
from __future__ import annotations

import base64
import csv
import importlib
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.database as database
from innovation import config as innovation_config
from innovation.attacks.adv_glasses import faces
from innovation.attacks.adv_glasses.evaluate import frame_times
from innovation.demo.live import (
    DEFAULT_INPAINTER_CKPT,
    DEFAULT_PURIFIER_CKPT,
    DEFAULT_STUDENT_CKPT,
    LiveEngine,
    consensus_decision,
    inspect_attack_slot,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ATTACK_RUN = Path("results/innovation/20261120_222915_advglasses_impersonate")

REQUIRED_BASE_PATHS = [
    Path("checkpoints/method3_best.pth"),
    Path("checkpoints/liveness_best.pth"),
    DEFAULT_PURIFIER_CKPT,
    DEFAULT_INPAINTER_CKPT,
    DEFAULT_STUDENT_CKPT,
    Path("data/innovation/gallery"),
    Path("data/innovation/gallery_people"),
    Path("data/innovation/defense/band_template.png"),
    Path("data/innovation/defense/maskset/G16.png"),
    Path("data/innovation/defense/maskset/F.png"),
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


@pytest.fixture
def temp_db(monkeypatch):
    path = Path(tempfile.mkdtemp()) / "attendance.db"
    monkeypatch.setattr(database, "DB_PATH", path)
    database.init_db()
    return path


# ── Unit tests (no data/ or checkpoints needed) ──────────────────────────────


def test_live_config_getters(monkeypatch, tmp_path):
    monkeypatch.delenv("INNOVATION_LIVE_FRAME_RUN", raising=False)
    monkeypatch.delenv("INNOVATION_LIVE_RING_RUN", raising=False)
    assert innovation_config.live_frame_run() is None
    assert innovation_config.live_ring_run() is None

    fdir = tmp_path / "frame_run"
    rdir = tmp_path / "ring_run"
    fdir.mkdir()
    rdir.mkdir()
    monkeypatch.setenv("INNOVATION_LIVE_FRAME_RUN", str(fdir))
    monkeypatch.setenv("INNOVATION_LIVE_RING_RUN", str(rdir))
    assert innovation_config.live_frame_run() == fdir
    assert innovation_config.live_ring_run() == rdir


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


def test_live_routes_hidden_when_innovation_disabled(monkeypatch, temp_db):
    monkeypatch.setenv("INNOVATION_ENABLED", "0")
    import backend.main as main

    main = importlib.reload(main)
    client = TestClient(main.app)
    assert client.get("/api/innovation/live/config").status_code == 404


def test_live_api_loading_and_smoother_reset_unit(monkeypatch, temp_db):
    monkeypatch.setenv("INNOVATION_ENABLED", "1")
    monkeypatch.delenv("INNOVATION_LIVE_FRAME_RUN", raising=False)
    monkeypatch.delenv("INNOVATION_LIVE_RING_RUN", raising=False)

    import innovation.live_api as live_api
    import backend.main as main

    main = importlib.reload(main)

    # Create a tiny valid JPEG frame
    dummy = np.full((64, 64, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", dummy)
    assert ok
    frame_url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    # 1. While loading: WS replies {"status": "loading"}
    pending_fut = MagicMock()
    pending_fut.done.return_value = False
    monkeypatch.setattr(live_api, "_engine", None)
    monkeypatch.setattr(live_api, "_load_future", pending_fut)
    monkeypatch.setattr(live_api, "_load_error", None)
    monkeypatch.setattr(live_api, "_start_loading", lambda: pending_fut)

    client = TestClient(main.app)
    cfg = client.get("/api/innovation/live/config").json()
    assert cfg == {
        "ready": False,
        "glasses_available": {"frame": False, "ring": False},
        "victims": {"frame": None, "ring": None},
    }

    with client.websocket_connect("/ws/innovation/live") as ws:
        ws.send_json({"frame": frame_url, "controls": {"liveness": True, "glasses": "none", "defense": "none"}})
        assert ws.receive_json() == {"status": "loading"}

    # 2. Once engine ready: smoother resets when liveness flips False -> True
    fake_smoother = MagicMock()
    fake_engine = MagicMock()
    fake_engine.glasses_available = {"frame": False, "ring": False}
    fake_engine.victims = {"frame": None, "ring": None}
    fake_engine.make_smoother.return_value = fake_smoother
    fake_engine.process.return_value = {
        "face_detected": True,
        "bbox": [1, 2, 30, 30],
        "eyes_ok": True,
        "skipped": False,
        "liveness": {"label": "Real", "score": 0.99, "is_real": True},
        "decision": {"id": "owner", "display": "Owner", "similarity": 0.85, "kind": "accepted"},
        "branches": None,
        "composited": None,
        "latency_ms": 12.3,
    }
    monkeypatch.setattr(live_api, "_engine", fake_engine)

    cfg_ready = client.get("/api/innovation/live/config").json()
    assert cfg_ready["ready"] is True

    with client.websocket_connect("/ws/innovation/live") as ws:
        # Invalid frame
        ws.send_json({"frame": "not-an-image", "controls": {"liveness": False, "glasses": "none", "defense": "none"}})
        assert ws.receive_json() == {"error": "invalid frame"}

        # Frame 1 with liveness=False
        ws.send_json({"frame": frame_url, "controls": {"liveness": False, "glasses": "none", "defense": "none"}, "gen": 1})
        r1 = ws.receive_json()
        assert r1["decision"]["id"] == "owner"
        assert r1["gen"] == 1
        assert fake_smoother.reset.call_count == 0

        # Frame 2 with liveness=True -> smoother.reset() called
        ws.send_json({"frame": frame_url, "controls": {"liveness": True, "glasses": "none", "defense": "none"}, "gen": 2})
        r2 = ws.receive_json()
        assert r2["decision"]["id"] == "owner"
        assert fake_smoother.reset.call_count == 1

    # DB remains untouched
    assert database.get_today_attendance() == []

    monkeypatch.setattr(live_api, "_engine", None)
    monkeypatch.setattr(live_api, "_load_future", None)
    monkeypatch.delenv("INNOVATION_ENABLED", raising=False)
    importlib.reload(main)


def test_live_api_sends_composited_before_decision(monkeypatch, temp_db):
    """With glasses on, the pasted frame goes out in an early partial message, then the decision."""
    monkeypatch.setenv("INNOVATION_ENABLED", "1")

    import innovation.live_api as live_api
    import backend.main as main

    main = importlib.reload(main)

    dummy = np.full((64, 64, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", dummy)
    assert ok
    frame_url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def fake_process(*args, on_composited=None, **kwargs):
        if on_composited is not None:
            on_composited("data:image/jpeg;base64,AAAA")
        return {
            "face_detected": True,
            "bbox": [1, 2, 30, 30],
            "eyes_ok": True,
            "skipped": False,
            "liveness": {"label": "Real", "score": 0.99, "is_real": True},
            "decision": {"id": "p01", "display": "P01", "similarity": 0.7, "kind": "impersonation"},
            "branches": None,
            "composited": "data:image/jpeg;base64,AAAA",
            "latency_ms": 10.0,
            "timing_ms": {"glasses": 3.0, "face": 4.0, "defense": 3.0},
        }

    fake_engine = MagicMock()
    fake_engine.glasses_available = {"frame": True, "ring": False}
    fake_engine.victims = {"frame": "p01", "ring": None}
    fake_engine.make_smoother.return_value = MagicMock()
    fake_engine.process.side_effect = fake_process
    monkeypatch.setattr(live_api, "_engine", fake_engine)

    client = TestClient(main.app)
    with client.websocket_connect("/ws/innovation/live") as ws:
        ws.send_json({"frame": frame_url, "controls": {"liveness": True, "glasses": "frame", "defense": "none"}, "gen": 7})
        early = ws.receive_json()
        assert early == {"partial": True, "composited": "data:image/jpeg;base64,AAAA", "gen": 7}
        final = ws.receive_json()
        assert final["decision"]["kind"] == "impersonation"
        assert final["composited"] is None
        assert final["gen"] == 7
        assert final["timing_ms"]["glasses"] == 3.0

    assert database.get_today_attendance() == []

    monkeypatch.setattr(live_api, "_engine", None)
    monkeypatch.setattr(live_api, "_load_future", None)
    monkeypatch.delenv("INNOVATION_ENABLED", raising=False)
    importlib.reload(main)


def test_live_overlay_endpoint(monkeypatch, temp_db):
    """The display-only glasses picture is served per slot; unknown or unconfigured slots give 404."""
    monkeypatch.setenv("INNOVATION_ENABLED", "1")

    import innovation.live_api as live_api
    import backend.main as main

    main = importlib.reload(main)
    sprite = {"png": "data:image/png;base64,AAAA", "width": 400, "height": 150,
              "eyes": [[110.0, 80.0], [290.0, 80.0]], "victim": "p01"}
    monkeypatch.setattr(live_api, "overlay_sprite", lambda run: sprite if run else None)
    monkeypatch.setenv("INNOVATION_LIVE_FRAME_RUN", "results/innovation/some_run")
    monkeypatch.delenv("INNOVATION_LIVE_RING_RUN", raising=False)

    client = TestClient(main.app)
    assert client.get("/api/innovation/live/overlay/frame").json() == sprite
    assert client.get("/api/innovation/live/overlay/ring").status_code == 404
    assert client.get("/api/innovation/live/overlay/bogus").status_code == 404

    monkeypatch.delenv("INNOVATION_ENABLED", raising=False)
    importlib.reload(main)


def test_overlay_sprite_real_slot():
    """Real attack run -> RGBA PNG in template space with the template eye positions."""
    from innovation.demo.live import overlay_sprite

    run = Path("results/innovation/20261120_222915_advglasses_impersonate")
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
    session_dir = Path("data/innovation/frames/owner/s6_vary")
    ref_csv = Path("results/innovation/20261122_103727_demo_render/frames.csv")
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
    session_dir = Path("data/innovation/frames/p01_attack/a3_vary")
    ref_csv = Path("results/innovation/20261122_104047_demo_render/frames.csv")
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

    for mode in ("none", "purifier", "certified"):
        smoother = engine.make_smoother()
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
            assert res["eyes_ok"] is bool(int(row["eyes_ok"])), f"{f.name} {mode} eyes_ok mismatch"
            assert res["decision"]["id"] == row["decision_id"], f"{f.name} {mode} decision_id mismatch"

            actual_is_real = "" if res["skipped"] else str(int(bool(res["liveness"]["is_real"])))
            assert actual_is_real == row["is_real"], f"{f.name} {mode} is_real mismatch"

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

            if row["similarity"] != "":
                assert abs(res["decision"]["similarity"] - float(row["similarity"])) <= 1e-3, (
                    f"{f.name} {mode} sim {res['decision']['similarity']} != {row['similarity']}"
                )

            if mode == "certified":
                if not res["skipped"]:
                    assert res["branches"] is not None
                    assert res["branches"]["G16"]["id"] == row["g16_match_id"]
                    assert res["branches"]["F"]["id"] == row["f_match_id"]
                    assert abs(res["branches"]["G16"]["sim"] - float(row["g16_sim"])) <= 1e-3
                    assert abs(res["branches"]["F"]["sim"] - float(row["f_sim"])) <= 1e-3


# ── End-to-end WebSocket smoke test ─────────────────────────────────────────


def test_ws_smoke_all_defenses(monkeypatch, temp_db):
    session_dir = Path("data/innovation/frames/owner/s6_vary")
    _skip_if_missing(session_dir)

    files = faces.list_images(session_dir)
    times = frame_times(files)
    files.sort(key=lambda f: (f.parent.name, times[str(f)]))
    img = cv2.imread(str(files[min(3, len(files) - 1)]))
    assert img is not None
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    monkeypatch.setenv("INNOVATION_ENABLED", "1")
    monkeypatch.delenv("INNOVATION_LIVE_FRAME_RUN", raising=False)
    monkeypatch.delenv("INNOVATION_LIVE_RING_RUN", raising=False)

    import innovation.live_api as live_api
    import backend.main as main

    monkeypatch.setattr(live_api, "_engine", None)
    monkeypatch.setattr(live_api, "_load_future", None)
    monkeypatch.setattr(live_api, "_load_error", None)
    main = importlib.reload(main)

    client = TestClient(main.app)
    cfg_before = client.get("/api/innovation/live/config").json()
    assert set(cfg_before.keys()) == {"ready", "glasses_available", "victims"}
    assert cfg_before["ready"] is False

    with client.websocket_connect("/ws/innovation/live") as ws:
        for defense in ("none", "purifier", "certified"):
            payload: dict[str, Any] = {}
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                ws.send_json(
                    {
                        "frame": data_url,
                        "controls": {"liveness": True, "glasses": "none", "defense": defense},
                    }
                )
                payload = ws.receive_json()
                if payload.get("status") == "loading":
                    time.sleep(0.1)
                    continue
                break
            assert "error" not in payload, payload
            assert payload.get("status") != "loading"
            assert payload["face_detected"] is True
            assert isinstance(payload["bbox"], list) and len(payload["bbox"]) == 4
            assert isinstance(payload["eyes_ok"], bool)
            assert payload["skipped"] is False
            assert set(payload["liveness"].keys()) >= {"label", "score"}
            assert set(payload["decision"].keys()) == {"id", "display", "similarity", "kind"}
            assert payload["composited"] is None
            assert isinstance(payload["latency_ms"], (int, float)) and payload["latency_ms"] >= 0.0
            if defense == "certified":
                assert set(payload["branches"].keys()) == {"G16", "F"}
                for br in ("G16", "F"):
                    assert set(payload["branches"][br].keys()) == {"id", "sim"}
            else:
                assert payload["branches"] is None

    cfg_after = client.get("/api/innovation/live/config").json()
    assert cfg_after["ready"] is True
    assert database.get_today_attendance() == []

    monkeypatch.setattr(live_api, "_engine", None)
    monkeypatch.setattr(live_api, "_load_future", None)
    monkeypatch.delenv("INNOVATION_ENABLED", raising=False)
    importlib.reload(main)
