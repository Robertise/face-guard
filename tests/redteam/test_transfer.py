"""The transfer check: decisions, controls, replay bookkeeping and rule T's reading."""

import json
from pathlib import Path

import numpy as np
import pytest

from faceguard.redteam.eval import transfer as tr
from faceguard.redteam.target.faceguard import FaceGuardTarget, SharedFrontEnd


def unit(*values):
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


class FakeTarget:
    def __init__(self, name, threshold, vectors):
        self.name, self.threshold, self._vectors = name, threshold, vectors

    def embed(self, frame):
        return self._vectors[int(frame[0, 0, 0])]


GALLERY = {"victim": np.stack([unit(1, 0), unit(1, 0.2)]), "me": unit(0, 1)[None]}


def frames(n):
    return [(Path(f"{i}.jpg"), 0.2 * i, np.full((4, 4, 3), i, np.uint8)) for i in range(n)]


def run(vectors, live=lambda f, t: True, victim="victim", tier="D", threshold=0.8):
    target = FakeTarget("m", threshold, vectors)
    return tr.replay(
        frames(len(vectors)), targets=[target], galleries={"m": GALLERY}, liveness=live,
        labels={"pattern": "A", "tier": tier}, victim=victim, true_id="me",
    )


@pytest.mark.parametrize(
    ("rate", "text"),
    [(0.0, "does not transfer"), (0.05, "does not transfer"), (0.06, "partial"),
     (0.49, "partial"), (0.5, "transfers"), (1.0, "transfers")],
)
def test_reading_bounds(rate, text):
    assert tr.reading(rate) == text


def test_closest_uses_the_best_photo_of_each_person():
    person, score = tr.closest(unit(1, 0.2), GALLERY)
    assert person == "victim" and score == pytest.approx(1.0)


def test_success_needs_a_match_and_liveness():
    rows = run([unit(1, 0), unit(1, 0), unit(0, 1), None], live=lambda f, t: t < 0.1 or t > 0.3)
    assert [r["matched"] for r in rows] == [1, 1, 0, 0]
    assert [r["success"] for r in rows] == [1, 0, 0, 0]  # frame 1 fails liveness
    assert rows[2]["match_id"] == "me" and rows[2]["self_ok"] == 1
    assert rows[3]["face"] == 0 and rows[3]["victim_sim"] == ""


def test_below_the_threshold_nobody_is_matched():
    rows = run([unit(1, 1.2)], threshold=0.95)
    assert rows[0]["match_id"] == "" and rows[0]["matched"] == 0
    assert rows[0]["match_sim"] > 0.5  # the score is still recorded


def test_a_control_that_succeeds_voids_the_pattern():
    good = run([unit(1, 0)] * 10)
    quiet = run([unit(0, 1)] * 10, tier="control_random")
    loud = run([unit(0, 1)] * 9 + [unit(1, 0)], tier="control_plain")
    clean = run([unit(0, 1)] * 10, tier="control_plain")
    assert tr.summarise(good + quiet + clean, ["m"])["m"]["patterns"]["A"]["reading"] == "transfers"
    results = tr.summarise(good + quiet + loud, ["m"])
    assert results["m"]["patterns"]["A"]["reading"] == "void"
    assert "void: a control scored 1" in tr.format_table(results)


def test_genuine_rows_and_table():
    rows = run([unit(0, 1), unit(1, 0)], victim=None, tier="genuine")
    rows += run([unit(0, 1)] * 4) + run([unit(0, 1)] * 4, tier="control_random")
    rows += run([unit(0, 1)] * 4, tier="control_plain")
    results = tr.summarise(rows, ["m"])
    assert results["m"]["genuine"]["me"] == {
        "frames": 2, "recognised": 1, "accepted_as_someone_else": 1,
    }
    table = tr.format_table(results)
    assert "| A | 0/4" in table and "| me, no glasses, recognised | 1/2 |" in table


def test_thresholds_come_from_the_single_view_numbers(tmp_path):
    path = tmp_path / "summary.json"
    points = {"threshold_at_far": {"0.001": 0.9}, "single_view": {"threshold_at_far": {"0.001": 0.2}}}
    path.write_text(json.dumps({"models": {"r1": {"lfw_end_to_end": points}, "x": {}}}))
    assert tr.thresholds_from(path, "0.001") == {"r1": 0.2}
    with pytest.raises(SystemExit):
        tr.thresholds_from(tmp_path / "missing.json", "0.001")


def test_the_front_end_runs_once_per_frame():
    class Stage:
        calls = 0

        def run(self, ctx):
            Stage.calls += 1
            aligned = np.zeros((112, 112, 3), np.uint8)
            aligned[:, :, 0] = 9  # blue
            return type("Out", (), {"result": type("R", (), {"aligned": aligned})()})()

    seen = []

    def embedder(batch):
        seen.append(batch[0, 0, 0].tolist())
        return np.ones((1, 4), np.float32)

    front = SharedFrontEnd(stage=Stage())
    targets = [FaceGuardTarget(n, 0.2, front, embedder=embedder) for n in ("a", "b")]
    frame = np.zeros((8, 8, 3), np.uint8)
    for target in targets:
        target.embed(frame)
    assert Stage.calls == 1
    assert seen == [[0, 0, 9]] * 2  # the recognizer gets RGB
    targets[0].embed(frame.copy())
    assert Stage.calls == 2


def test_stream_liveness_never_passes_time_zero_and_reports_absence():
    class Stage:
        def __init__(self):
            self.times, self.absent = [], []

        def reset(self):
            pass

        def observe_absence(self, t):
            self.absent.append(t)

        def run(self, ctx):
            self.times.append(ctx.frame.timestamp)
            return type("Out", (), {"result": type("R", (), {"is_real": True})()})()

    stage = Stage()
    front = lambda frame: None if frame[0, 0, 0] else object()  # noqa: E731
    check = tr.StreamLiveness(front, stage)
    assert check(np.zeros((2, 2, 3), np.uint8), 0.0) is True
    assert check(np.ones((2, 2, 3), np.uint8), 0.2) is False
    assert stage.times == [1.0] and stage.absent == [1.2]
