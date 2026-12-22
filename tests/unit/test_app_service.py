"""The app service with stand-in stages: matching, statuses, the log, enrolment, re-enrolment."""

from __future__ import annotations

import numpy as np
import pytest

from faceguard.app.config import AppConfig, AppConfigError, load_app_config
from faceguard.app.draw import GREEN, GREY, ORANGE, RED, annotate, colour_for, mirror_box
from faceguard.app.render import enroll_badge
from faceguard.app.service import (
    LOG_EVERY_S,
    FaceGuardService,
    ServiceError,
)
from faceguard.core import Pipeline, StageOutput
from faceguard.liveness import GateStatus
from faceguard.pose import Pose
from faceguard.stages.frontend import FaceBox, FrontEndResult
from faceguard.stages.headpose import HeadPoseResult
from faceguard.stages.lighting import LightingStage
from faceguard.stages.liveness import LivenessResult
from faceguard.stages.recognition import RecognitionStage
from faceguard.store import Store

# A "face" in these tests is a 112 x 112 picture of one flat colour, which the stand-in recognizer
# turns into an embedding; two faces of the same person are the same colour, plus a little noise.
ADA = (200, 40, 40)
BOB = (40, 200, 40)
CAT = (40, 40, 200)


def face(colour, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.empty((112, 112, 3), np.float32)
    img[:] = colour
    return np.clip(img + rng.normal(0, 2, img.shape), 1, 255).astype(np.uint8)


NOBODY = np.zeros((112, 112, 3), np.uint8)


def colour_embedder(batch_rgb: np.ndarray) -> np.ndarray:
    mean = batch_rgb.reshape(len(batch_rgb), -1, 3).mean(axis=1)
    return (mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float32)


class FakeFront:
    name = "frontend"

    def run(self, ctx):
        if ctx.frame.image.mean() < 1:
            return StageOutput(result=None, stop="no_face")
        box = FaceBox(10, 10, 60, 60, 0.9)
        return StageOutput(
            result=FrontEndResult(box=box, faces_detected=1, aligned=ctx.frame.image)
        )


class FakeLiveness:
    """Says what ``states`` says, one per call; remembers what it was told."""

    name = "liveness"

    def __init__(self, states=("Real",)):
        self.states = list(states)
        self.calls = 0
        self.absent = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def observe_absence(self, t):
        self.absent.append(t)

    def run(self, ctx):
        self.calls += 1
        label = self.states[min(self.calls - 1, len(self.states) - 1)]
        result = LivenessResult(label, label == "Real", 0.9, 0.9, True, GateStatus.OK)
        stops = {
            "Real": None,
            "Checking": "checking",
            "Fake": "spoof",
            "Move closer": "move_closer",
        }
        return StageOutput(result=result, stop=stops[label])


class FakePose:
    """Reports the poses in ``poses``, one per call (the last one repeats)."""

    name = "headpose"

    def __init__(self, poses=("front",)):
        self.poses = list(poses)
        self.calls = 0

    def run(self, ctx):
        pose_bin = self.poses[min(self.calls, len(self.poses) - 1)]
        self.calls += 1
        pose = Pose(0.0, 0.0, 0.0, np.eye(3), np.zeros(3), 0.1)
        return StageOutput(result=HeadPoseResult(pose, pose_bin, pose_bin == "front"))


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make_service(
    *, states=("Real",), poses=("front",), config=None, store=None, with_liveness=True
):
    liveness = FakeLiveness(states)
    pose = FakePose(poses)
    recognition = RecognitionStage(model="r1", embedder=colour_embedder)
    stages = [FakeFront()] + ([liveness] if with_liveness else []) + [pose, recognition]
    clock = Clock()
    service = FaceGuardService(
        Pipeline(stages), store or Store(), config or AppConfig(threshold=0.9999), clock
    )
    return service, liveness, pose, clock


def enrol(service, name, colour, poses=("front",)):
    session = service.start_enrollment(name)
    service.pipeline.stages[2].poses = list(poses)  # FakePose is the third stage
    service.pipeline.stages[2].calls = 0
    for i in range(len(poses)):
        session.feed(face(colour, seed=i))
    session.finish()


# ── Statuses ───────────────────────────────────────────────────────────────────────────────


def test_empty_gallery_is_said_plainly():
    service, *_ = make_service()
    report = service.process(face(ADA))
    assert report.status == "empty_gallery" and "Enroll" in report.message
    assert report.embedding is not None and report.box == [10, 10, 60, 60]


def test_enrolled_person_is_accepted_and_a_stranger_is_not():
    service, *_ = make_service()
    enrol(service, "Ada", ADA)
    enrol(service, "Bob", BOB)
    accepted = service.process(face(ADA, seed=5))
    assert accepted.status == "accepted" and accepted.match.label == "Ada"
    assert accepted.message == "Hello, Ada." and accepted.label.startswith("Ada ")
    stranger = service.process(face(CAT))
    assert stranger.status == "unknown" and stranger.match.label is None
    assert "Not recognised" in stranger.message and stranger.label.startswith("unknown ")


def test_no_face_tells_liveness_nobody_is_there_and_is_not_logged():
    service, liveness, *_ = make_service()
    report = service.process(NOBODY, timestamp=42.0)
    assert report.status == "no_face" and report.stopped_by == "frontend"
    assert liveness.absent == [42.0] and liveness.calls == 0
    assert service.store.recent_events() == []


@pytest.mark.parametrize(
    ("liveness_label", "status", "text"),
    [
        ("Fake", "spoof", "photo or a screen"),
        ("Checking", "checking", "Checking"),
        ("Move closer", "move_closer", "closer"),
    ],
)
def test_liveness_stops_become_statuses_and_hide_the_embedding(liveness_label, status, text):
    service, *_ = make_service(states=(liveness_label,))
    report = service.process(face(ADA))
    assert report.status == status and text in report.message
    assert report.embedding is None and report.match is None
    assert report.stopped_by == "liveness"
    assert report.results["liveness"].label == liveness_label


def test_photos_skip_liveness():
    service, liveness, *_ = make_service(states=("Fake",))
    report = service.process(face(ADA), live=False)
    assert liveness.calls == 0 and report.status == "empty_gallery"


def test_timings_and_total_are_reported():
    service, *_ = make_service()
    report = service.process(face(ADA))
    assert set(report.timings_ms) == {"frontend", "liveness", "headpose", "recognition"}
    assert report.total_ms == pytest.approx(sum(report.timings_ms.values()))


def test_the_pipeline_needs_a_recognition_stage():
    with pytest.raises(ServiceError, match="recognition"):
        FaceGuardService(Pipeline([FakeFront()]), Store())


# ── Thresholds ─────────────────────────────────────────────────────────────────────────────


def test_threshold_comes_from_config_then_database():
    config = AppConfig(threshold=0.3, thresholds={"r1": 0.55})
    service, *_ = make_service(config=config)
    assert service.threshold == 0.55
    service.set_threshold(0.7)
    assert service.threshold == 0.7
    with pytest.raises(ServiceError):
        service.set_threshold(1.5)


def test_lowering_the_threshold_accepts_a_similar_stranger():
    service, *_ = make_service(config=AppConfig(threshold=0.9999))
    enrol(service, "Ada", ADA)
    close = (190, 60, 50)
    assert service.process(face(close)).status == "unknown"
    service.set_threshold(0.95)
    assert service.process(face(close)).status == "accepted"


# ── The log ────────────────────────────────────────────────────────────────────────────────


def test_repeated_results_are_logged_once_per_interval():
    service, _, _, clock = make_service()
    enrol(service, "Ada", ADA)
    service.store.clear_events()
    for _ in range(5):
        service.process(face(ADA), timestamp=clock.t)
    assert [e.outcome for e in service.store.recent_events()] == ["accepted"]
    clock.t += LOG_EVERY_S + 1
    service.process(face(ADA), timestamp=clock.t)
    assert len(service.store.recent_events()) == 2
    service.process(face(CAT), timestamp=clock.t)  # a different outcome is logged at once
    assert service.store.recent_events()[0].outcome == "unknown"


def test_log_false_keeps_a_frame_out_of_the_log():
    service, *_ = make_service()
    enrol(service, "Ada", ADA)
    service.store.clear_events()
    service.process(face(ADA), log=False)
    assert service.store.recent_events() == []


def test_a_spoof_attempt_is_logged():
    service, *_ = make_service(states=("Fake",))
    service.process(face(ADA))
    (event,) = service.store.recent_events()
    assert event.outcome == "spoof" and event.person is None


# ── Enrolment ──────────────────────────────────────────────────────────────────────────────


def test_enrolment_collects_poses_and_saves_only_on_finish():
    service, _, pose, _ = make_service(poses=("front", "left", "left", "right"))
    session = service.start_enrollment("  Ada  ")
    step = session.feed(face(ADA, 0))
    assert step.just_captured == "front" and step.captured == ("front",) and step.can_finish
    assert "left" in step.message and not step.complete
    assert service.store.people() == []  # nothing saved yet
    step = session.feed(face(ADA, 1))
    assert step.just_captured == "left"
    step = session.feed(face(ADA, 2))  # the same pose again
    assert step.just_captured is None and "Already have the left view" in step.message
    step = session.feed(face(ADA, 3))
    assert step.captured == ("front", "left", "right")
    assert session.finish() == ["front", "left", "right"]
    (person,) = service.store.people()
    assert person.name == "Ada" and person.templates == {"r1": 3}
    assert service.store.gallery("r1").poses == ["front", "left", "right"]
    assert service.store.recent_events()[0].kind == "enroll"
    with pytest.raises(ServiceError, match="finished"):
        session.feed(face(ADA))


def test_enrolment_completes_when_every_pose_is_captured():
    service, *_ = make_service(poses=("front", "left", "right", "up", "down"))
    session = service.start_enrollment("Ada")
    step = None
    for i in range(5):
        step = session.feed(face(ADA, i))
    assert step.complete and step.remaining == () and "All views captured" in step.message


def test_enrolment_needs_the_minimum_views_and_a_live_face():
    service, *_ = make_service(
        states=("Checking", "Fake", "Real"), config=AppConfig(enroll_min_poses=2)
    )
    session = service.start_enrollment("Ada")
    assert session.feed(face(ADA)).just_captured is None  # still checking
    assert session.feed(face(ADA)).report.status == "spoof"
    step = session.feed(face(ADA))
    assert step.just_captured == "front" and not step.can_finish
    with pytest.raises(ServiceError, match="at least 2"):
        session.finish()


def test_enrolment_refuses_a_face_that_belongs_to_someone_else():
    service, *_ = make_service()
    enrol(service, "Ada", ADA)
    session = service.start_enrollment("Fake Ada")
    step = session.feed(face(ADA, 9))
    assert step.just_captured is None and "already enrolled as Ada" in step.message


def test_duplicate_margin_raises_the_bar_for_refusing_a_face():
    """A margin above the threshold lets a close (but not close enough) face through."""
    strict, *_ = make_service(config=AppConfig(threshold=0.5, duplicate_margin=0.0))
    enrol(strict, "Ada", ADA)
    assert "already enrolled" in strict.start_enrollment("X").feed(face(ADA, 9)).message
    lenient, *_ = make_service(config=AppConfig(threshold=0.5, duplicate_margin=0.6))
    enrol(lenient, "Ada", ADA)
    step = lenient.start_enrollment("X").feed(face(ADA, 9))
    assert step.just_captured == "front"


def test_enrolment_rejects_empty_and_taken_names_and_resets_liveness():
    service, liveness, *_ = make_service()
    enrol(service, "Ada", ADA)
    before = liveness.resets
    with pytest.raises(ServiceError, match="already enrolled"):
        service.start_enrollment("ada")
    with pytest.raises(ServiceError, match="name"):
        service.start_enrollment("   ")
    service.start_enrollment("Bob")
    assert liveness.resets == before + 1


def test_enrolment_asks_for_a_view_when_the_head_is_between_two():
    service, *_ = make_service(poses=(None,))
    step = service.start_enrollment("Ada").feed(face(ADA))
    assert step.just_captured is None and "straight at the camera" in step.message


def test_enrolment_without_a_face_says_so():
    service, *_ = make_service()
    step = service.start_enrollment("Ada").feed(NOBODY)
    assert "No face found" in step.message and step.just_captured is None


def test_only_configured_poses_are_collected():
    service, *_ = make_service(
        poses=("up", "front"), config=AppConfig(enroll_poses=("front", "left"))
    )
    session = service.start_enrollment("Ada")
    step = session.feed(face(ADA))
    assert step.just_captured is None and "not needed" in step.message
    assert session.feed(face(ADA)).just_captured == "front"


# ── Deleting and re-enrolling ──────────────────────────────────────────────────────────────


def test_the_box_says_what_happens_to_each_view_while_enrolling():
    service, *_ = make_service(poses=("front", "left", "left"))
    session = service.start_enrollment("Ada")
    first = enroll_badge(session.feed(face(ADA, 0)))
    assert first == ("captured", "captured: front")
    assert colour_for(first[0]) == GREEN
    session.feed(face(ADA, 1))
    waiting = enroll_badge(session.feed(face(ADA, 2)))  # the left view again
    assert waiting == ("next_view", "next: right")
    assert colour_for(waiting[0]) == ORANGE


def test_the_enrolment_box_keeps_the_name_of_a_face_that_is_already_taken():
    service, *_ = make_service()
    enrol(service, "Ada", ADA)
    status, label = enroll_badge(service.start_enrollment("Eve").feed(face(ADA, 9)))
    assert status == "accepted"
    assert label.startswith("Ada ")


def test_the_enrolment_box_shows_a_refusal_as_it_is():
    service, *_ = make_service(states=("Fake",))
    assert enroll_badge(service.start_enrollment("Ada").feed(face(ADA))) == ("spoof", "NOT LIVE")


def test_deleting_a_person_takes_effect_at_once():
    service, *_ = make_service()
    enrol(service, "Ada", ADA)
    assert service.process(face(ADA)).status == "accepted"
    assert service.delete_person("Ada") == 1
    assert service.process(face(ADA)).status == "empty_gallery"


def test_reembed_makes_templates_for_the_new_model_from_stored_crops():
    import cv2

    store = Store()
    store.add_person("Ada")
    ok, png = cv2.imencode(".png", face(ADA))
    store.add_template("Ada", "old", "front", np.ones(3, np.float32), png.tobytes())
    store.add_template("Ada", "old", "front", np.ones(3, np.float32), png.tobytes())  # a duplicate
    store.add_person("NoCrop")
    service, *_ = make_service(store=store, config=AppConfig(threshold=0.99))
    assert service.process(face(ADA)).status == "empty_gallery"
    assert service.reembed() == {"Ada": 1}
    assert service.store.gallery("r1").labels == ["Ada"]
    assert service.process(face(ADA, 3)).status == "accepted"
    assert service.reembed() == {}  # nothing left to do


# ── Config, building, drawing ──────────────────────────────────────────────────────────────


def test_config_defaults_and_a_full_file(tmp_path):
    default = load_app_config(None)  # configs/app.yaml: one threshold per model we ship
    assert default.threshold_for("r1") == 0.48 and default.threshold_for("r2") == 0.36
    path = tmp_path / "app.yaml"
    path.write_text(
        "threshold: 0.4\nthresholds: {p1: 0.28}\nmodels_dir: m\n"
        "enroll: {poses: [front, left], min_poses: 2}\n"
    )
    cfg = load_app_config(path)
    assert cfg.threshold_for("p1") == 0.28 and cfg.threshold_for("r2") == 0.4
    assert cfg.enroll_poses == ("front", "left") and cfg.enroll_min_poses == 2
    assert str(cfg.models_dir) == "m"


@pytest.mark.parametrize(
    "text",
    [
        "bogus: 1",
        "enroll: {poses: [sideways]}",
        "enroll: {poses: [front], min_poses: 3}",
        "enroll: {poses: []}",
        "enroll: {nope: 1}",
        "threshold: 2",
        "- a list",
    ],
)
def test_bad_config_is_refused(tmp_path, text):
    path = tmp_path / "app.yaml"
    path.write_text(text)
    with pytest.raises(AppConfigError):
        load_app_config(path)


def test_shipped_app_config_is_valid():
    cfg = load_app_config("configs/app.yaml")
    assert cfg.threshold_for("p1") < 0.5 and cfg.enroll_poses[0] == "front"


def test_building_from_a_pipeline_without_the_model_files_explains_what_is_missing(tmp_path):
    pytest.importorskip("onnxruntime")
    pipeline = tmp_path / "pipeline.yaml"
    pipeline.write_text("version: 1\nstages:\n  - name: recognition\n    params: {model: p1}\n")
    with pytest.raises(ServiceError, match="p1_buffalo_l.onnx not found"):
        FaceGuardService.from_config(
            AppConfig(), database=":memory:", models_dir=tmp_path, pipeline_path=pipeline
        )


def test_annotate_draws_in_the_status_colour_and_leaves_the_input_alone():
    picture = np.full((200, 300, 3), 50, np.uint8)
    out = annotate(picture, [100, 80, 80, 80], "accepted", "Ada 0.71")
    assert (picture == 50).all() and not np.array_equal(out, picture)
    assert tuple(out[80, 140]) == GREEN  # on the top edge of the box
    assert np.array_equal(annotate(picture, None, "accepted", "x"), picture)
    assert colour_for("spoof") == RED and colour_for("whatever") == GREY


def lit_service(threshold=0.5):
    """A service with the real lighting stage; the pose comes from the stand-in."""
    stages = [FakeFront(), FakePose(), LightingStage()]
    stages.append(RecognitionStage(model="r1", embedder=colour_embedder))
    return FaceGuardService(Pipeline(stages), Store(), AppConfig(threshold=threshold), Clock())


def grey_face(level, spread=0):
    """A flat face, with a bright stripe down the middle when ``spread`` is given."""
    image = np.full((112, 112, 3), level, np.uint8)
    image[:, 50:62] += np.uint8(spread)
    return image


def test_mirroring_a_box_twice_gives_it_back():
    assert mirror_box([10, 5, 60, 40], 112) == [42, 5, 60, 40]
    assert mirror_box(mirror_box([10, 5, 60, 40], 112), 112) == [10, 5, 60, 40]
    assert mirror_box(None, 112) is None


def test_nobody_is_recognised_in_the_dark():
    service = lit_service()
    session = service.start_enrollment("Ada")
    assert session.feed(grey_face(130)).just_captured == "front"
    session.finish()
    assert service.process(grey_face(130)).status == "accepted"

    # The same colour in the dark would match perfectly; the run must stop before that.
    report = service.process(grey_face(40))
    assert report.status == "too_dark" and report.match is None and report.embedding is None
    assert "Too dark" in report.message and report.label == "too dark"
    assert service.store.recent_events()[0].outcome == "accepted"  # the dark frame is not logged


def test_dim_light_may_recognise_but_not_enrol():
    service = lit_service()
    session = service.start_enrollment("Ada")
    step = session.feed(grey_face(90))  # above the limit to recognise, below the one to enrol
    assert step.just_captured is None and "More light" in step.message
    assert enroll_badge(step) == ("too_dark", "more light needed")
    assert not step.can_finish
    assert session.feed(grey_face(130)).just_captured == "front"
    session.finish()
    assert service.process(grey_face(90)).status == "accepted"
