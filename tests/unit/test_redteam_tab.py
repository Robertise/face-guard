"""The Red team tab: result text, data-URL decoding and the stream handler with a fake engine."""

import base64

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("gradio")

from faceguard.app import redteam_tab as tab  # noqa: E402


def _result(kind="rejected", **extra):
    base = {
        "skipped": False,
        "liveness": {"label": "Real", "score": 0.5, "is_real": True},
        "decision": {
            "id": "p01" if kind != "rejected" else "",
            "display": "P01",
            "similarity": 0.7,
            "kind": kind,
        },
        "branches": None,
        "composited": None,
        "latency_ms": 12.0,
    }
    base.update(extra)
    return base


def test_describe_flags_a_successful_attack():
    text = tab.describe(_result("impersonation"), "frame", "none", "p01")
    assert "attack succeeded" in text and "optimised" in text


def test_describe_accept_reject_skip_and_branches():
    assert "accepted as P01" in tab.describe(_result("accepted"), "none", "purifier", None)
    assert "rejected" in tab.describe(_result("rejected"), "none", "none", None)
    assert "No face" in tab.describe({"skipped": True}, "none", "none", None)
    branches = {"G16": {"id": "p01", "sim": 0.61}, "F": {"id": "", "sim": 0.2}}
    text = tab.describe(_result("rejected", branches=branches), "none", "certified", None)
    assert "G16 → p01 (0.61)" in text and "F → nobody" in text


def test_decode_data_url_roundtrip():
    img = np.full((20, 30, 3), 90, np.uint8)
    url = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img)[1]).decode()
    assert tab.decode_data_url(url).shape == (20, 30, 3)
    assert tab.decode_data_url(None) is None and tab.decode_data_url("nope") is None


class FakeEngine:
    glasses_available = {"frame": True, "ring": False}
    victims = {"frame": "p01", "ring": None}

    def __init__(self):
        self.calls = []

    def make_smoother(self):
        return object()

    def process(self, img, t_sec, glasses, defense, liveness, smoother):
        self.calls.append((glasses, defense, img.shape))
        return _result("impersonation")


def test_stream_handler_pastes_runs_and_resets_the_smoother():
    engine = FakeEngine()
    handlers = tab.RedTeamHandlers(lambda: engine)
    frame = np.zeros((48, 64, 3), np.uint8)
    picture, text, state = handlers.run(frame, "frame", "none", None)
    assert "attack succeeded" in text and picture.shape == (48, 64, 3)
    assert engine.calls == [("frame", "none", (48, 64, 3))]
    first = state["smoother"]
    _, _, state = handlers.run(frame, "frame", "none", state)
    assert state["smoother"] is first  # same settings: the temporal window continues
    _, _, state = handlers.run(frame, "frame", "purifier", state)
    assert state["smoother"] is not first  # a new setting starts a new window


def test_unconfigured_glasses_and_engine_errors_are_reported_not_raised():
    handlers = tab.RedTeamHandlers(FakeEngine)
    _, text, _ = handlers.run(np.zeros((4, 4, 3), np.uint8), "ring", "none", None)
    assert "not configured" in text
    assert handlers.run(None, "none", "none", None)[1] == "Waiting for the camera."

    def broken():
        raise FileNotFoundError("no weights")

    _, text, _ = tab.RedTeamHandlers(broken).run(
        np.zeros((4, 4, 3), np.uint8), "none", "none", None
    )
    assert "Error" in text and "no weights" in text


def test_building_the_tab_does_not_load_the_research_models():
    import gradio as gr

    loaded = []

    def broken():
        loaded.append(1)
        raise FileNotFoundError("checkpoint not found: checkpoints/method3_best.pth")

    with gr.Blocks():
        handlers = tab.build_redteam_tab(gr, broken)
    assert not loaded  # it can take a minute, so the app must not wait for it at startup

    text = handlers.status()  # what the "Check setup" button shows
    assert loaded and "not ready" in text and "method3_best" in text
