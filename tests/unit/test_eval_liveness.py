"""Scoring and replay of recorded liveness clips (no camera, no model: stages are faked)."""

from __future__ import annotations

import csv
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from faceguard.cli import app
from faceguard.core import StageOutput
from faceguard.eval import liveness as ev
from faceguard.eval.liveness import FrameRecord


def rec(t, state, label="real", scenario="clip", raw=None, p=None, box=None, idx=0, session="s1"):
    return FrameRecord(
        person="p",
        session=session,
        scenario=scenario,
        label=label,
        frame_idx=idx,
        t=t,
        state=state,
        p_live=p,
        raw_is_real=raw,
        box=box,
    )


def clip_of(states, start=0.0, step=0.5, **kw):
    return [rec(start + i * step, s, idx=i, **kw) for i, s in enumerate(states)]


# --- scoring ----------------------------------------------------------------------------------


def test_warmup_second_is_not_scored():
    # Frames before t=1.0 are all wrong, the rest right: the score must ignore the wrong ones.
    states = ["Fake"] * 2 + ["Real"] * 4  # t = 0, .5 | 1, 1.5, 2, 2.5
    score = ev.score_clip(clip_of(states))
    assert score.scored_frames == 4
    assert (score.windows, score.correct_windows) == (2, 2)


def test_window_is_real_when_half_the_frames_are_real():
    # one window (t=1.0 and 1.5): exactly half Real -> Real, so a real clip scores it correct
    score = ev.score_clip(clip_of(["Fake", "Fake", "Real", "Fake"]))
    assert (score.windows, score.correct_windows) == (1, 1)
    # the same window is wrong for a spoof clip
    spoof = ev.score_clip(clip_of(["Fake", "Fake", "Real", "Fake"], label="spoof"))
    assert (spoof.windows, spoof.correct_windows) == (1, 0)
    # a window with fewer than half Real frames is not Real, so a real clip gets it wrong
    below = ev.score_clip(clip_of(["Real", "Real", "Fake", "Fake"]))
    assert (below.windows, below.correct_windows) == (1, 0)


def test_spoof_clip_all_fake_scores_everything():
    score = ev.score_clip(clip_of(["Fake"] * 8, label="spoof"))
    assert score.correct_windows == score.windows == 3
    assert score.first_real_s is None


def test_a_frame_without_a_face_is_not_real():
    states = ["Real", "Real", ev.NO_FACE, ev.NO_FACE, ev.NO_FACE, ev.NO_FACE]
    score = ev.score_clip(clip_of(states))  # windows at t=1 (No face, No face) and t=2 (same)
    assert score.no_face_frames == 4
    assert score.correct_windows == 0


def test_flips_count_changes_between_real_and_not_real():
    states = ["Real", "Real", "Real", "Fake", "Real", "Fake"]  # scored: t=1..2.5
    score = ev.score_clip(clip_of(states))
    # scored states: Real(1.0) Fake(1.5) Real(2.0) Fake(2.5) -> 3 flips
    assert score.flips == 3
    assert score.duration_s == pytest.approx(1.5)


def test_first_real_time_is_measured_from_the_clip_start():
    score = ev.score_clip(clip_of(["Checking", "Checking", "Checking", "Real", "Real"], start=10.0))
    assert score.first_real_s == pytest.approx(1.5)


def test_raw_frame_accuracy_uses_the_single_frame_decision():
    flags = [True, True, True, False]  # scored frames are the last two: True, False
    records = [rec(0.5 * i, "Real", raw=flag, idx=i) for i, flag in enumerate(flags)]
    assert ev.score_clip(records).raw_correct_frames == 1
    # a frame without a decision counts as "not real": right for a spoof clip
    spoof = [rec(0.5 * i, ev.NO_FACE, label="spoof", idx=i) for i in range(4)]
    assert ev.score_clip(spoof).raw_correct_frames == 2


def test_empty_clip_is_rejected():
    with pytest.raises(ValueError):
        ev.score_clip([])


def test_summary_combines_clips_and_checks_targets():
    good = clip_of(["Real"] * 6, scenario="real_still", session="a")
    bad = clip_of(["Real"] * 2 + ["Fake"] * 4, scenario="real_still", session="b")
    spoof = clip_of(["Fake"] * 6, scenario="spoof_video", label="spoof", session="a")
    summary = ev.summarise(good + bad + spoof)
    still = summary["scenarios"]["real_still"]
    assert still["windows"] == 4 and still["window_score"] == 0.5
    assert still["target"] == 0.95 and not still["meets_target"]
    assert summary["scenarios"]["spoof_video"]["window_score"] == 1.0
    assert summary["scenarios"]["spoof_video"]["target"] == 0.90
    assert summary["meets_targets"] is False
    assert [(c["scenario"], c["session"]) for c in summary["clips"]] == [
        ("real_still", "a"),
        ("spoof_video", "a"),
        ("real_still", "b"),
    ]


def test_targets_are_inclusive_and_all_scenarios_must_pass():
    ok = ev.summarise(
        clip_of(["Real"] * 6, scenario="real_still")
        + clip_of(["Fake"] * 6, scenario="spoof_video", label="spoof")
    )
    assert ok["meets_targets"] is True
    assert ev.summarise([])["meets_targets"] is False


# --- reading recordings -----------------------------------------------------------------------


def write_manifest(folder: Path, rows, header=ev.MANIFEST_COLUMNS):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def test_load_recordings_sorts_by_clip_and_time(tmp_path):
    write_manifest(
        tmp_path / "p" / "s1",
        [
            ["p", "s1", "b_clip", "spoof", 0, 0.1, "p/s1/b/0.png"],
            ["p", "s1", "a_clip", "real", 1, 0.9, "p/s1/a/1.png"],
            ["p", "s1", "a_clip", "real", 0, 0.2, "p/s1/a/0.png"],
        ],
    )
    recordings = ev.load_recordings(tmp_path)
    assert [(r.scenario, r.frame_idx) for r in recordings] == [
        ("a_clip", 0),
        ("a_clip", 1),
        ("b_clip", 0),
    ]
    assert recordings[0].path == tmp_path / "p/s1/a/0.png"
    assert list(ev.group_clips(recordings)) == [("p", "s1", "a_clip"), ("p", "s1", "b_clip")]


def test_load_recordings_rejects_bad_files(tmp_path):
    with pytest.raises(ev.EvalError, match="no manifest"):
        ev.load_recordings(tmp_path)
    write_manifest(tmp_path / "x", [["p", "s", "c", "maybe", 0, 0.0, "f.png"]])
    with pytest.raises(ev.EvalError, match="label"):
        ev.load_recordings(tmp_path)
    write_manifest(tmp_path / "x", [], header=("person", "session"))
    with pytest.raises(ev.EvalError, match="missing columns"):
        ev.load_recordings(tmp_path)


# --- replay with fake stages ------------------------------------------------------------------


@dataclass
class FakeBox:
    values: tuple[int, int, int, int]

    def as_xywh(self):
        return list(self.values)


@dataclass
class FakeFront:
    box: FakeBox


@dataclass
class FakeLive:
    label: str
    p_live: float
    raw_is_real: bool
    gate: str = "ok"


class FakeFrontend:
    """Returns no face for frames whose first pixel is 0, a box otherwise."""

    def __init__(self):
        self.timestamps = []

    def run(self, ctx):
        self.timestamps.append(ctx.frame.timestamp)
        if ctx.frame.image[0, 0, 0] == 0:
            return StageOutput(result=None, stop="no_face")
        return StageOutput(result=FakeFront(FakeBox((10, 20, 30, 40))))


class FakeLiveness:
    threshold = 0.25

    def __init__(self):
        self.resets = 0
        self.absent = []

    def reset(self):
        self.resets += 1

    def observe_absence(self, t=None):
        self.absent.append(t)

    def run(self, ctx):
        value = float(ctx.frame.image[0, 0, 0]) / 255
        label = "Real" if value >= self.threshold else "Fake"
        return StageOutput(result=FakeLive(label, value, value >= self.threshold))


def clip_recordings(values, label="real", scenario="clip", times=None):
    times = times or [0.5 * i for i in range(len(values))]
    return [
        ev.Recording("p", "s1", scenario, label, i, t, Path(f"img{i}.png"))
        for i, t in enumerate(times)
    ], {Path(f"img{i}.png"): np.full((8, 8, 3), v, np.uint8) for i, v in enumerate(values)}


def test_replay_passes_times_and_reports_absence():
    clip, images = clip_recordings([200, 0, 50], times=[0.0, 0.5, 1.0])
    front, live = FakeFrontend(), FakeLiveness()
    records = ev.replay_clip(clip, front, live, read_image=images.get)
    assert [r.state for r in records] == ["Real", ev.NO_FACE, "Fake"]
    assert live.resets == 1
    assert live.absent == [0.5]  # the smoother is told about the empty frame, with its time
    assert front.timestamps[0] > 0  # t = 0.0 would mean "unset" to the stage, so it is nudged
    assert records[0].box == (10, 20, 30, 40) and records[0].p_live == pytest.approx(200 / 255)
    assert records[1].box is None and records[1].p_live is None
    assert records[0].ms_frontend >= 0


def test_replay_skips_missing_images():
    clip, images = clip_recordings([200, 200, 200])
    del images[Path("img1.png")]
    records = ev.replay_clip(clip, FakeFrontend(), FakeLiveness(), read_image=images.get)
    assert [r.frame_idx for r in records] == [0, 2]


def test_replay_can_recompress_frames():
    pytest.importorskip("cv2")
    clip, images = clip_recordings([200])
    seen = []

    class Spy(FakeFrontend):
        def run(self, ctx):
            seen.append(ctx.frame.image)
            return super().run(ctx)

    ev.replay_clip(clip, Spy(), FakeLiveness(), jpeg_quality=50, read_image=images.get)
    assert seen[0].shape == (8, 8, 3) and seen[0].dtype == np.uint8


# --- legacy comparison ------------------------------------------------------------------------


def test_comparison_with_legacy_counts_each_case():
    mine = [
        rec(1.0, "Real", p=0.80, box=(10, 10, 100, 100), idx=0),
        rec(1.5, "Fake", p=0.10, box=(10, 10, 100, 100), idx=1),
        rec(2.0, ev.NO_FACE, idx=2),
        rec(2.5, "Real", p=0.5, box=(0, 0, 50, 50), idx=3),
        rec(3.0, ev.NO_FACE, idx=4),
        rec(3.5, "Real", p=0.5, box=(0, 0, 50, 50), idx=9),  # not in the legacy file
    ]
    legacy = {
        ("p", "s1", "clip", 0): {"p": 0.78, "box": (10, 12, 100, 99)},
        ("p", "s1", "clip", 1): {"p": 0.30, "box": (10, 10, 100, 100)},  # other side of 0.25
        ("p", "s1", "clip", 2): {"p": 0.4, "box": (1, 1, 1, 1)},  # legacy saw a face, new did not
        ("p", "s1", "clip", 3): {"p": None, "box": None},  # new saw one, legacy did not
        ("p", "s1", "clip", 4): {"p": None, "box": None},
    }
    out = ev.compare_with_legacy(mine, legacy, threshold=0.25)
    assert out["face_in_both"] == 2
    assert out["face_only_in_legacy"] == 1 and out["face_only_in_new"] == 1
    assert out["no_face_in_both"] == 1 and out["frames_not_in_legacy"] == 1
    assert out["max_box_diff_px"] == 2
    assert out["p_live_diff_max"] == pytest.approx(0.2)
    assert (out["decisions_agree"], out["decisions_compared"]) == (1, 2)


def test_read_legacy_rows(tmp_path):
    path = tmp_path / "frames.csv"
    path.write_text(
        "person,session,scenario,label,frame_idx,t,frame_w,face_x,face_y,face_w,face_h,p_run3\n"
        "p,s1,clip,real,0,0.1,640,1,2,3,4,0.5\n"
        "p,s1,clip,real,1,0.3,640,,,,,\n"
    )
    rows = ev.read_legacy_rows(path, "p_run3")
    assert rows[("p", "s1", "clip", 0)] == {"p": 0.5, "box": (1, 2, 3, 4)}
    assert rows[("p", "s1", "clip", 1)] == {"p": None, "box": None}
    with pytest.raises(ev.EvalError, match="p_other"):
        ev.read_legacy_rows(path, "p_other")


# --- the whole run and the command ------------------------------------------------------------


@pytest.fixture
def dataset(tmp_path):
    cv2 = pytest.importorskip("cv2")
    root = tmp_path / "capture"
    rows = []
    for scenario, label, value in (("real_still", "real", 220), ("spoof_video", "spoof", 10)):
        for i in range(6):
            rel = f"p/s1/{scenario}/{i:05d}.png"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / rel), np.full((16, 16, 3), value, np.uint8))
            rows.append(["p", "s1", scenario, label, i, 0.5 * i, rel])
    write_manifest(root / "p" / "s1", rows)
    return root


def test_run_eval_writes_all_outputs(dataset, tmp_path):
    out = tmp_path / "out"
    summary = ev.run_eval(dataset, out, frontend=FakeFrontend(), liveness=FakeLiveness())
    assert summary["meets_targets"] is True
    assert summary["scenarios"]["real_still"]["window_score"] == 1.0
    assert summary["scenarios"]["spoof_video"]["window_score"] == 1.0
    saved = json.loads((out / "summary.json").read_text())
    assert saved["frames"] == 12
    meta = json.loads((out / "meta.json").read_text())
    assert meta["warmup_s"] == 1.0 and meta["frames"] == 12 and meta["threshold"] == 0.25
    with (out / "frames.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12 and set(rows[0]) == set(ev.FRAME_COLUMNS)
    assert rows[0]["state"] == "Real" and rows[0]["face_w"] == "30"


def test_run_eval_limits_frames_per_clip(dataset, tmp_path):
    summary = ev.run_eval(
        dataset, tmp_path / "o", frontend=FakeFrontend(), liveness=FakeLiveness(), max_frames=2
    )
    assert summary["frames"] == 4


def test_run_eval_fails_when_no_image_can_be_read(tmp_path):
    write_manifest(tmp_path / "s", [["p", "s", "c", "real", 0, 0.0, "missing.png"]])
    with pytest.raises(ev.EvalError, match="could be read"):
        ev.run_eval(tmp_path, tmp_path / "o", frontend=FakeFrontend(), liveness=FakeLiveness())


def test_table_lists_every_scenario(dataset, tmp_path):
    summary = ev.run_eval(dataset, tmp_path / "o", frontend=FakeFrontend(), liveness=FakeLiveness())
    table = ev.format_table(summary)
    assert "real_still" in table and "spoof_video" in table and "target" in table


def test_command_reports_missing_data_with_exit_code_2(tmp_path):
    result = CliRunner().invoke(app, ["eval", "liveness", "--data", str(tmp_path / "none")])
    assert result.exit_code == 2
    assert "no manifest.csv" in result.output


def test_a_score_exactly_on_the_target_meets_it():
    real = clip_of(["Real"] * 20 + ["Fake"], step=1.0, scenario="real_still")  # 19 of 20 windows
    spoof = clip_of(["Fake"] * 10 + ["Real"], step=1.0, scenario="spoof_video", label="spoof")
    summary = ev.summarise(real + spoof)
    assert summary["scenarios"]["real_still"]["window_score"] == 0.95
    assert summary["scenarios"]["spoof_video"]["window_score"] == 0.9
    assert summary["meets_targets"] is True


def test_real_recordings_smoke():
    """With the real models and recordings present, a short replay runs end to end."""
    data = Path("data/liveness_capture")
    if not data.is_dir() or not (Path("models") / "liveness.onnx").is_file():
        pytest.skip("needs data/liveness_capture and models/liveness.onnx")
    pytest.importorskip("mediapipe")
    pytest.importorskip("onnxruntime")
    with tempfile.TemporaryDirectory() as out:
        summary = ev.run_eval(data, Path(out), max_frames=12)
        assert summary["frames"] > 0 and summary["scenarios"]
        with (Path(out) / "frames.csv").open() as handle:
            for row in csv.DictReader(handle):
                if row["p_live"]:
                    assert 0.0 <= float(row["p_live"]) <= 1.0


def test_gated_frames_are_counted_per_scenario():
    records = [
        rec_gate(0.5 * i, g)
        for i, g in enumerate(["too_far", "too_far", "too_far", "ok", "too_far"])
    ]
    summary = ev.summarise(records)
    # scored frames are t >= 1.0: gates too_far, ok, too_far -> 2 of 3
    assert summary["scenarios"]["far"]["gated_rate"] == pytest.approx(0.6667)


def rec_gate(t, gate):
    return FrameRecord(
        person="p",
        session="s1",
        scenario="far",
        label="spoof",
        frame_idx=int(t * 2),
        t=t,
        state="Move closer" if gate != "ok" else "Fake",
        gate=gate,
    )


def test_weak_clips_lists_failing_clips_worst_first_and_the_table_shows_them():
    good = clip_of(["Real"] * 6, scenario="real_still", session="a")
    half = clip_of(
        ["Real", "Real", "Real", "Fake", "Fake", "Fake"], scenario="real_still", session="b"
    )
    zero = clip_of(["Fake"] * 6, scenario="real_still", session="c")
    spoof_ok = clip_of(["Fake"] * 6, scenario="spoof_video", label="spoof", session="a")
    summary = ev.summarise(good + half + zero + spoof_ok)
    weak = ev.weak_clips(summary)
    assert [c["session"] for c in weak] == ["c", "b"]
    assert weak[0]["target"] == 0.95
    table = ev.format_table(summary)
    assert "clips below their target" in table and "gated" in table
    assert "clips below" not in ev.format_table(ev.summarise(good + spoof_ok))
