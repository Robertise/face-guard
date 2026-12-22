"""The benchmark runner and the text the UI shows."""

from __future__ import annotations

import time

import numpy as np
import pytest
from typer.testing import CliRunner

from faceguard.app import render
from faceguard.app.service import EnrollStep, FrameReport
from faceguard.bench import BenchError, bench_pipeline, format_bench, iter_frames
from faceguard.cli import app
from faceguard.core import Pipeline, StageOutput
from faceguard.core.match import Match
from faceguard.lighting import LightingStats
from faceguard.pose import Pose
from faceguard.stages.emotion import EmotionResult
from faceguard.stages.headpose import HeadPoseResult
from faceguard.stages.lighting import LightingResult
from faceguard.stages.liveness import LivenessResult
from faceguard.store import Event, Person

cv2 = pytest.importorskip("cv2")


# ── bench ──────────────────────────────────────────────────────────────────────────────────


class SleepStage:
    def __init__(self, name, seconds, stop_on=None):
        self.name, self.seconds, self.stop_on = name, seconds, stop_on
        self.calls = 0

    def run(self, ctx):
        self.calls += 1
        time.sleep(self.seconds)
        stop = "boom" if self.stop_on is not None and self.calls in self.stop_on else None
        return StageOutput(result=self.calls, stop=stop)


def test_bench_reports_each_stage_and_the_whole(tmp_path):
    first, second = SleepStage("a", 0.002), SleepStage("b", 0.006)
    frames = (np.zeros((8, 8, 3), np.uint8) for _ in range(12))
    result = bench_pipeline(Pipeline([first, second]), frames, warmup=2)
    assert (
        result["frames"] == 10 and first.calls == 12
    )  # the warm-up frames ran but are not counted
    assert result["stages"]["b"]["mean_ms"] > result["stages"]["a"]["mean_ms"]
    assert result["stages"]["a"]["n"] == 10
    whole = result["pipeline"]
    assert (
        whole["mean_ms"] >= result["stages"]["a"]["mean_ms"] + result["stages"]["b"]["mean_ms"] - 1
    )
    assert result["fps"] == pytest.approx(1000.0 / whole["mean_ms"])
    assert whole["p95_ms"] >= whole["p50_ms"] > 0
    text = format_bench({**result, "machine": {"threads": 1}})
    assert "| a |" in text and "whole pipeline" in text and "frames per second" in text


def test_bench_counts_frames_that_stop_early_and_times_only_what_ran():
    stage = SleepStage("a", 0.0, stop_on={3, 4})
    after = SleepStage("b", 0.0)
    frames = (np.zeros((4, 4, 3), np.uint8) for _ in range(6))
    result = bench_pipeline(Pipeline([stage, after]), frames, warmup=0)
    assert result["stopped_early"] == {"a:boom": 2}
    assert result["stages"]["b"]["n"] == 4
    assert "a:boom x2" in format_bench({**result, "machine": {"threads": 1}})


def test_bench_needs_frames_after_the_warm_up():
    with pytest.raises(BenchError, match="no frames"):
        bench_pipeline(Pipeline([SleepStage("a", 0)]), iter([np.zeros((2, 2, 3), np.uint8)]), 5)


def test_iter_frames_from_pictures_repeats_them_to_fill_the_count(tmp_path):
    for i in range(2):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((6, 6, 3), 40 * i + 10, np.uint8))
    frames = list(iter_frames(tmp_path, 5))
    assert len(frames) == 5 and frames[0][0, 0, 0] == 10 and frames[1][0, 0, 0] == 50
    assert frames[2][0, 0, 0] == 10


def test_iter_frames_from_a_video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (16, 16))
    for i in range(7):
        writer.write(np.full((16, 16, 3), i * 20, np.uint8))
    writer.release()
    assert len(list(iter_frames(path, 100))) == 7
    assert len(list(iter_frames(path, 3))) == 3


def test_iter_frames_errors_name_the_problem(tmp_path):
    with pytest.raises(BenchError, match="no pictures"):
        list(iter_frames(tmp_path, 3))
    with pytest.raises(BenchError, match="neither"):
        list(iter_frames(tmp_path / "nope.txt", 3))
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(BenchError):
        list(iter_frames(broken, 3))


def test_bench_command_reports_missing_source_and_models(tmp_path):
    runner = CliRunner()
    result = runner.invoke(app, ["bench", str(tmp_path / "missing")])
    assert result.exit_code == 2 and "neither" in result.output
    pictures = tmp_path / "pics"
    pictures.mkdir()
    cv2.imwrite(str(pictures / "a.png"), np.zeros((8, 8, 3), np.uint8))
    result = runner.invoke(
        app, ["bench", str(pictures), "--models-dir", str(tmp_path / "no_models"), "--frames", "2"]
    )
    assert result.exit_code == 2 and "error" in result.output.lower()


# ── render ─────────────────────────────────────────────────────────────────────────────────


def full_report(**changes) -> FrameReport:
    stats = LightingStats(150.0, 100, 200, 0, 0)
    results = {
        "liveness": LivenessResult("Real", True, 0.93, 0.88, True, "ok"),
        "headpose": HeadPoseResult(
            Pose(12.4, -3.6, 1.2, np.eye(3), np.zeros(3), 0.5), "front", True
        ),
        "lighting": LightingResult(
            "dark", True, "gamma", LightingStats(40.0, 0, 0, 0, 0), stats, None
        ),
        "emotion": EmotionResult("happy", 0.8, {"happy": 0.8}),
    }
    report = FrameReport(
        status="accepted",
        message="Hello, Ada.",
        model="r1",
        match=Match("Ada", 0.71234, 0, True),
        results=results,
        timings_ms={"frontend": 10.0, "recognition": 20.0},
    )
    for key, value in changes.items():
        setattr(report, key, value)
    return report


def test_status_text_leads_with_the_verdict_and_lists_every_stage_that_ran():
    text = render.status_markdown(full_report(), threshold=0.3)
    assert text.startswith("### Hello, Ada.")
    for expected in (
        "Ada · score 0.712", "threshold 0.30", "Real (p_live 0.93", "yaw +12°, pitch -4°",
        "dark, fixed with gamma", "brightness 40 → 150", "happy", "r1 · 30 ms",
    ):  # fmt: skip
        assert expected in text


def test_status_text_for_an_empty_gallery_and_a_plain_stop():
    text = render.status_markdown(
        FrameReport(status="empty_gallery", message="Nobody is enrolled yet.", model="r1")
    )
    assert "gallery is empty" in text and "Liveness" not in text
    text = render.status_markdown(full_report(match=Match(None, 0.05, 0, False)))
    assert "nobody · score 0.050" in text


def test_stage_rows_show_what_each_stage_found_and_where_it_stopped():
    from faceguard.stages.frontend import FaceBox, FrontEndResult

    front = FrontEndResult(
        box=FaceBox(1, 2, 90, 80, 0.93), faces_detected=1, aligned=np.zeros((1, 1, 3))
    )
    report = full_report(
        results={**full_report().results, "frontend": front},
        timings_ms={"frontend": 12.34, "liveness": 3.0, "headpose": 0.5, "lighting": 0.4},
    )
    rows = {r[0]: r for r in render.stage_rows(report)}
    assert (
        rows["frontend"][1] == 12.3
        and "90x80" in rows["frontend"][2]
        and "aligned" in rows["frontend"][2]
    )
    assert rows["liveness"][2].startswith("Real") and rows["headpose"][2].endswith("→ front")
    assert rows["lighting"][2] == "dark → gamma"
    stopped = full_report(stopped_by="liveness", stop_reason="spoof", timings_ms={"liveness": 1.0})
    assert render.stage_rows(stopped)[0][2] == "STOPPED: spoof"


def make_step(**changes):
    values = {
        "message": "Captured the front view. Turn your head to your left.",
        "captured": ("front",),
        "remaining": ("left", "right"),
        "just_captured": "front",
        "can_finish": True,
        "complete": False,
        "report": full_report(),
    }
    values.update(changes)
    return EnrollStep(**values)


def test_progress_shows_ticks_and_when_finish_is_possible():
    text = render.progress_markdown(make_step(), ("front", "left", "right"))
    assert "✅ front ⬜ left ⬜ right" in text and "press **Finish** now" in text
    done = render.progress_markdown(make_step(complete=True, remaining=()), ("front",))
    assert "All views captured" in done
    early = render.progress_markdown(make_step(can_finish=False), ("front",))
    assert "Finish" not in early
    assert "press **Start**" in render.progress_markdown(None)


def test_people_and_event_rows():
    people = [
        Person("Ada", 1_700_000_000.0, {"r1": 3, "p1": 1}),
        Person("Bob", 1_700_000_000.0, {}),
    ]
    rows = render.people_rows(people, "r1")
    assert rows[0][:3] == ["Ada", 3, "p1 (1), r1 (3)"] and rows[1][1:3] == [0, "-"]
    events = [Event(1_700_000_000.0, "recognize", "Ada", 0.71234, "accepted", "r1, 20 ms"),
              Event(1_700_000_001.0, "recognize", None, None, "unknown", "")]  # fmt: skip
    rows = render.event_rows(events)
    assert rows[0][1:] == ["recognize", "accepted", "Ada", 0.712, "r1, 20 ms"]
    assert rows[1][3:5] == ["", ""]


def test_benchmark_tab_shows_saved_tables_and_always_the_limits(tmp_path):
    empty = render.benchmark_markdown(tmp_path)
    assert "No results yet" in empty and "What these numbers do not say" in empty
    table = tmp_path / "results/recognition/eval/table.md"
    table.parent.mkdir(parents=True)
    table.write_text("| model | lfw |\n|---|---|\n| r1 | 99.1 |\n")
    text = render.benchmark_markdown(tmp_path)
    assert "| r1 | 99.1 |" in text and "No results yet" not in text
    assert "do not say" in text


def test_status_line():
    from faceguard.store import Store

    store = Store()
    store.add_person("Ada")
    store.add_template("Ada", "r1", "front", np.ones(2, np.float32), b"x")
    store.add_person("Bob")
    assert "1 of 2 people" in render.make_status_line(store, "r1", 0.3)
