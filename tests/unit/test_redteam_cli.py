"""The red-team command line forwards flags unchanged; capture writes the recorded layout."""

import csv
import importlib
import sys

import numpy as np
import pytest
from typer.testing import CliRunner

from faceguard.cli import app
from faceguard.redteam import capture
from faceguard.redteam.cli import COMMANDS

runner = CliRunner()


def test_every_command_points_at_a_module_with_main():
    for group, commands in COMMANDS.items():
        for name, (module, _) in commands.items():
            importlib.util.find_spec(module)
            assert importlib.util.find_spec(module) is not None, f"{group} {name}"


def test_flags_are_forwarded_unchanged(monkeypatch):
    seen = {}

    def main():
        seen["argv"] = list(sys.argv)

    pytest.importorskip("torch")
    import faceguard.redteam.attack.evaluate as evaluate

    monkeypatch.setattr(evaluate, "main", main)
    result = runner.invoke(
        app, ["redteam", "attack", "evaluate", "--run", "r", "--liveness", "--tiers", "a", "b"]
    )
    assert result.exit_code == 0, result.output
    assert seen["argv"][1:] == ["--run", "r", "--liveness", "--tiers", "a", "b"]
    assert sys.argv[0] != "faceguard redteam attack evaluate"  # restored afterwards


def test_help_goes_to_the_module(monkeypatch):
    pytest.importorskip("torch")
    import faceguard.redteam.defense.band as band

    got = {}
    monkeypatch.setattr(band, "main", lambda: got.update(argv=list(sys.argv)))
    assert runner.invoke(app, ["redteam", "defense", "band", "--help"]).exit_code == 0
    assert got["argv"][1:] == ["--help"]


def test_capture_rejects_unsafe_names(tmp_path):
    result = runner.invoke(
        app, ["capture", "--person", "../x", "--session", "s1", "--out", str(tmp_path)]
    )
    assert result.exit_code == 2
    assert "letters, digits" in result.output


def test_save_frames_layout_and_meta(tmp_path):
    frames = [(i * 200.0, np.full((480, 640, 3), i * 40, np.uint8)) for i in range(3)]
    folder = capture.save_frames(frames, tmp_path, "owner", "s1")
    assert [p.name for p in sorted(folder.glob("*.jpg"))] == ["0000.jpg", "0001.jpg", "0002.jpg"]
    with open(folder / "meta.csv") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["index", "client_ms", "bytes"]
    assert rows[2][:2] == ["1", "200.0"]
    with pytest.raises(capture.CaptureError, match="already has files"):
        capture.save_frames(frames, tmp_path, "owner", "s1")


def test_save_frames_resizes_to_640x480(tmp_path):
    import cv2

    folder = capture.save_frames([(0.0, np.zeros((100, 200, 3), np.uint8))], tmp_path, "p", "s")
    assert cv2.imread(str(folder / "0000.jpg")).shape[:2] == (480, 640)


class FakeCap:
    def __init__(self, ok=True, frames=2):
        self.ok, self.left, self.released = ok, frames, False

    def isOpened(self):  # noqa: N802
        return self.ok

    def read(self):
        self.left -= 1
        return self.left >= 0, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        self.released = True


def test_camera_frames_paces_and_releases():
    cap, sleeps, now = FakeCap(frames=3), [], [0.0]
    out = list(
        capture.camera_frames(
            3, 5.0, sleep=lambda s: sleeps.append(s), clock=lambda: now[0], opener=lambda _i: cap
        )
    )
    assert len(out) == 3 and cap.released
    assert sleeps == pytest.approx([0.0, 0.2, 0.4])


def test_camera_errors():
    with pytest.raises(capture.CaptureError, match="cannot open"):
        list(capture.camera_frames(1, 5.0, opener=lambda _i: FakeCap(ok=False)))
    cap = FakeCap(frames=1)
    with pytest.raises(capture.CaptureError, match="stopped after 1"):
        list(capture.camera_frames(3, 5.0, sleep=lambda s: None, opener=lambda _i: cap))
    assert cap.released
