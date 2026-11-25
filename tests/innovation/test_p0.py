"""
tests/innovation/test_p0.py
===========================
Innovation extension infrastructure: router mount and feature flags.
"""
import importlib
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.database as database
from innovation import config as cfg


@pytest.fixture
def temp_db(monkeypatch):
    path = Path(tempfile.mkdtemp()) / "attendance.db"
    monkeypatch.setattr(database, "DB_PATH", path)
    database.init_db()
    return path


def test_flag_off_leaves_the_api_unchanged(monkeypatch, temp_db):
    monkeypatch.setenv("INNOVATION_ENABLED", "0")
    import backend.main as main
    main = importlib.reload(main)
    client = TestClient(main.app)
    assert client.get("/api/innovation/config").status_code == 404
    assert client.get("/health").json() == {"status": "ok"}


def test_flag_on_mounts_router_and_frames_endpoints(monkeypatch, temp_db, tmp_path):
    monkeypatch.setenv("INNOVATION_ENABLED", "1")
    monkeypatch.delenv("INNOVATION_RESEARCH_MODE", raising=False)
    import innovation.api as api
    monkeypatch.setattr(api, "FRAMES_DIR", tmp_path / "frames")

    import backend.main as main
    main = importlib.reload(main)

    client = TestClient(main.app)
    conf = client.get("/api/innovation/config").json()
    assert conf == {"research_mode": False}

    # Frame capture requires research mode
    res = client.post(
        "/api/innovation/frames",
        data={"person": "user1", "session": "s1", "index": 0, "client_ms": 10.0},
        files={"file": ("frame.jpg", b"\xff\xd8\xff\xe0testjpeg", "image/jpeg")},
    )
    assert res.status_code == 403

    # Enable research mode and test saving a frame
    monkeypatch.setenv("INNOVATION_RESEARCH_MODE", "1")
    conf = client.get("/api/innovation/config").json()
    assert conf == {"research_mode": True}

    res = client.post(
        "/api/innovation/frames",
        data={"person": "user1", "session": "s1", "index": 0, "client_ms": 10.0},
        files={"file": ("frame.jpg", b"\xff\xd8\xff\xe0testjpeg", "image/jpeg")},
    )
    assert res.status_code == 200
    assert res.json() == {"saved": "user1/s1/0000.jpg"}
    assert (tmp_path / "frames" / "user1" / "s1" / "0000.jpg").exists()

    monkeypatch.delenv("INNOVATION_ENABLED", raising=False)
    monkeypatch.delenv("INNOVATION_RESEARCH_MODE", raising=False)
    importlib.reload(main)


def test_config_flags(monkeypatch):
    monkeypatch.setenv("INNOVATION_ENABLED", "true")
    monkeypatch.setenv("INNOVATION_RESEARCH_MODE", "0")
    assert cfg.enabled() and not cfg.research_mode()

    monkeypatch.setenv("INNOVATION_ENABLED", "0")
    monkeypatch.setenv("INNOVATION_RESEARCH_MODE", "1")
    assert not cfg.enabled() and cfg.research_mode()
