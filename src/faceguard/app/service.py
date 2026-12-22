"""The service the UI (and any script) talks to: run the pipeline, match, enrol, keep the log.

``FaceGuardService`` owns a pipeline and the database. It has no web code, so everything the app
does is testable without a browser.

How one camera frame is handled (:meth:`FaceGuardService.process`):

1. the pipeline runs: front-end, liveness, head pose, lighting, emotion (optional), recognition.
   A stage may stop it: no face, a photo or screen, a face too far or too near, a head turned too
   far. Whatever ran before the stop is kept, so the UI can still show it;
2. if recognition produced an embedding, it is compared with the enrolled faces of the same model
   and accepted when the best cosine score reaches the threshold;
3. a plain-language message and a status (``accepted``, ``unknown``, ``spoof`` ...) are returned.

Photos (an uploaded picture, not a camera stream) skip liveness: one still image cannot be judged
by a check that watches a face over a second or two. The app says so.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from faceguard.app.config import AppConfig
from faceguard.core import Context, Frame, Pipeline, load_pipeline_config
from faceguard.core.crops import face_crop
from faceguard.core.match import Match, best_match
from faceguard.pose import POSE_BINS, instruction_for
from faceguard.store import Store, StoreError

# What each way a run can end is called, and what the user is told.
MESSAGES = {
    "no_face": "No face found.",
    "no_landmarks": "Face not clear enough: face the camera and make sure it is lit.",
    "move_closer": "Move closer to the camera.",
    "move_back": "Move back from the camera.",
    "checking": "Checking that you are a live person...",
    "spoof": "Not a live face: looks like a photo or a screen.",
    "extreme_pose": "Turn your head towards the camera.",
    "pose_unreliable": "Face not clear enough to measure the head angle.",
    "pose_failed": "Face not clear enough to measure the head angle.",
    "too_dark": "Too dark to tell people apart. Turn on a light or face a window.",
}
MORE_LIGHT = "More light is needed to enrol. Turn on a light or face a window."
_STATUS_OF_STOP = {
    "no_face": "no_face",
    "no_landmarks": "no_face",
    "move_closer": "move_closer",
    "move_back": "move_back",
    "checking": "checking",
    "spoof": "spoof",
    "extreme_pose": "turn",
    "pose_unreliable": "turn",
    "pose_failed": "turn",
    "too_dark": "too_dark",
}
LOG_EVERY_S = 5.0  # a stream does not write a log line for every frame


class ServiceError(RuntimeError):
    """The service cannot do what was asked (missing model, bad name, ...)."""


@dataclass(slots=True)
class FrameReport:
    """Everything known about one frame, in a form the UI can show."""

    status: str
    message: str
    model: str
    box: list[int] | None = None
    stopped_by: str | None = None
    stop_reason: str | None = None
    match: Match | None = None
    gallery_size: int = 0
    crop: np.ndarray | None = None  # BGR crop the recognizer saw
    embedding: np.ndarray | None = None
    results: dict = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        return float(sum(self.timings_ms.values()))

    @property
    def label(self) -> str:
        """Short text for the box on the picture."""
        if self.status == "accepted" and self.match is not None:
            return f"{self.match.label} {self.match.score:.2f}"
        if self.status == "unknown" and self.match is not None:
            return f"unknown {self.match.score:.2f}"
        return {
            "spoof": "NOT LIVE",
            "checking": "checking...",
            "move_closer": "move closer",
            "move_back": "move back",
            "turn": "face the camera",
            "too_dark": "too dark",
            "empty_gallery": "nobody enrolled",
        }.get(self.status, self.status)


class FaceGuardService:
    def __init__(
        self,
        pipeline: Pipeline,
        store: Store,
        config: AppConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or AppConfig()
        self.store = store
        self.clock = clock
        self._lock = threading.RLock()
        self.pipeline = pipeline
        # Photos skip liveness; the two pipelines share every other stage object.
        self.photo_pipeline = Pipeline([s for s in pipeline.stages if s.name != "liveness"])
        self._by_name = {s.name: s for s in pipeline.stages}
        recognition = self._by_name.get("recognition")
        if recognition is None:
            raise ServiceError("the pipeline needs a `recognition` stage")
        self.recognition = recognition
        self.model: str = recognition.model
        self._gallery = None
        self._last_logged: tuple[str | None, str, float] | None = None
        self.last_report: FrameReport | None = None

    # ── building ───────────────────────────────────────────────────────────────────────────

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        *,
        database: str | Path | None = None,
        models_dir: str | Path | None = None,
        pipeline_path: str | Path | None = None,
    ) -> FaceGuardService:
        """Build the pipeline from its YAML file and open the database."""
        import faceguard.stages  # noqa: F401  (registers the stage types)
        from faceguard.core import REGISTRY, ConfigError

        models = models_dir or config.models_dir
        try:
            spec = load_pipeline_config(pipeline_path or config.pipeline)
            stages = []
            for item in spec.stages:
                if not item.enabled:
                    continue
                params = dict(item.params)
                if models is not None and item.use in _MODEL_STAGES:
                    params.setdefault("models_dir", str(models))
                stages.append(REGISTRY.build(item.use, item.name, params))
        except (ConfigError, FileNotFoundError, RuntimeError, ValueError) as exc:
            raise ServiceError(str(exc)) from exc
        return cls(Pipeline(stages), Store(database or config.database), config)

    # ── thresholds ─────────────────────────────────────────────────────────────────────────

    @property
    def threshold(self) -> float:
        stored = self.store.get_setting(f"threshold:{self.model}")
        return float(stored) if stored is not None else self.config.threshold_for(self.model)

    def set_threshold(self, value: float) -> None:
        if not -1.0 <= value <= 1.0:
            raise ServiceError("the threshold is a cosine score between -1 and 1")
        self.store.set_setting(f"threshold:{self.model}", repr(float(value)))

    # ── one frame ──────────────────────────────────────────────────────────────────────────

    def process(
        self,
        image_bgr: np.ndarray,
        *,
        live: bool = True,
        timestamp: float | None = None,
        log: bool = True,
    ) -> FrameReport:
        """Run the pipeline on one BGR frame and match the face.

        ``live=False`` is for a still photo: liveness is skipped. ``log=False`` keeps the frame
        out of the event log (the enrolment screen does not want a log line per frame).
        """
        t = self.clock() if timestamp is None else timestamp
        with self._lock:
            pipeline = self.pipeline if live else self.photo_pipeline
            ctx = pipeline.run(Frame(image=image_bgr, timestamp=t))
            if ctx.stop is not None and ctx.stop.reason == "no_face":
                self._tell_liveness_nobody_is_there(t)
            report = self._report(ctx)
            self.last_report = report
            if log:
                self._maybe_log(report, t)
            return report

    def _tell_liveness_nobody_is_there(self, t: float) -> None:
        liveness = self._by_name.get("liveness")
        if liveness is not None and hasattr(liveness, "observe_absence"):
            liveness.observe_absence(t)

    def _report(self, ctx: Context) -> FrameReport:
        front = ctx.results.get("frontend")
        box = front.box.as_xywh() if front is not None else None
        report = FrameReport(
            status="no_face",
            message=MESSAGES["no_face"],
            model=self.model,
            box=box,
            results=dict(ctx.results),
            timings_ms=dict(ctx.timings_ms),
            crop=face_crop(ctx),
        )
        if ctx.stop is not None:
            report.stopped_by, report.stop_reason = ctx.stop.stage, ctx.stop.reason
            report.status = _STATUS_OF_STOP.get(ctx.stop.reason, ctx.stop.reason)
            report.message = MESSAGES.get(ctx.stop.reason, f"Stopped: {ctx.stop.reason}.")
            return report
        embedding = ctx.results.get("recognition")
        if embedding is None:
            report.message = "No face to recognise."
            return report
        report.embedding = embedding.vector
        gallery = self._get_gallery()
        report.gallery_size = len(gallery.labels)
        if not gallery.labels:
            report.status = "empty_gallery"
            report.message = "Nobody is enrolled yet: use the Enroll tab."
            return report
        report.match = best_match(
            embedding.vector, gallery.embeddings, gallery.labels, self.threshold
        )
        if report.match.accepted:
            report.status = "accepted"
            report.message = f"Hello, {report.match.label}."
        else:
            report.status = "unknown"
            report.message = "Not recognised: no enrolled person matches this face."
        return report

    def _maybe_log(self, report: FrameReport, t: float) -> None:
        waiting = {"no_face", "checking", "move_closer", "move_back", "turn", "too_dark"}
        if report.status in waiting:
            return
        person = report.match.label if report.match and report.match.accepted else None
        key = (person, report.status)
        last = self._last_logged
        if last is not None and last[:2] == key and t - last[2] < LOG_EVERY_S:
            return
        self._last_logged = (*key, t)
        score = report.match.score if report.match is not None else None
        detail = f"{self.model}, {report.total_ms:.0f} ms"
        self.store.log_event("recognize", report.status, person, score, detail)

    # ── the gallery ────────────────────────────────────────────────────────────────────────

    def _get_gallery(self):
        if self._gallery is None:
            self._gallery = self.store.gallery(self.model)
        return self._gallery

    def invalidate(self) -> None:
        """Forget the cached gallery after the database changed."""
        self._gallery = None

    def delete_person(self, name: str) -> int:
        with self._lock:
            removed = self.store.delete_person(name)
            self.store.log_event("delete", "removed", name, None, f"{removed} templates")
            self.invalidate()
            return removed

    def reembed(self) -> dict[str, int]:
        """Enrol everyone again with the current model, from the crops kept in the database.

        Needed after switching the pipeline to another recognizer: embeddings of different models
        cannot be compared. Returns ``{name: templates made}``; people without any stored crop
        are skipped.
        """
        import cv2

        done: dict[str, int] = {}
        with self._lock:
            for person in self.store.people():
                if self.model in person.templates:
                    continue
                items = []
                seen: set[str] = set()
                for pose, png in self.store.crops(person.name):
                    if pose in seen:
                        continue
                    seen.add(pose)
                    crop = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
                    if crop is None:
                        continue
                    items.append((pose, self.recognition.embed_crop(crop), png))
                if items:
                    self.store.replace_templates(person.name, self.model, items)
                    done[person.name] = len(items)
            self.invalidate()
        return done

    # ── enrolment ──────────────────────────────────────────────────────────────────────────

    def start_enrollment(self, name: str) -> EnrollSession:
        name = " ".join(name.split())
        if not name:
            raise ServiceError("type a name first")
        if self.store.has_person(name):
            raise ServiceError(f"{name!r} is already enrolled; delete them first to start over")
        liveness = self._by_name.get("liveness")
        if liveness is not None:
            liveness.reset()  # the new person starts with a fresh liveness window
        return EnrollSession(self, name)


_MODEL_STAGES = {"liveness", "lighting", "emotion", "recognition", "frontend"}


@dataclass(frozen=True, slots=True)
class EnrollStep:
    """What the enrolment screen shows after a frame."""

    message: str
    captured: tuple[str, ...]
    remaining: tuple[str, ...]
    just_captured: str | None
    can_finish: bool
    complete: bool
    report: FrameReport


class EnrollSession:
    """Collects one clean photo per pose, then saves them together.

    Nothing is written to the database until :meth:`finish`, so closing the page half way leaves
    no half-enrolled person behind. A frame counts when the face is found, the liveness check
    says live (for camera frames), there is enough light, the head shows a pose still missing, and
    the face does not already belong to somebody else.
    """

    def __init__(self, service: FaceGuardService, name: str) -> None:
        self.service = service
        self.name = name
        self.poses = tuple(service.config.enroll_poses)
        self.min_poses = service.config.enroll_min_poses
        self._shots: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # pose -> (embedding, crop)
        self.finished = False

    @property
    def captured(self) -> tuple[str, ...]:
        return tuple(p for p in self.poses if p in self._shots)

    @property
    def remaining(self) -> tuple[str, ...]:
        return tuple(p for p in self.poses if p not in self._shots)

    def feed(self, image_bgr: np.ndarray, *, live: bool = True) -> EnrollStep:
        if self.finished:
            raise ServiceError("this enrolment is already finished")
        report = self.service.process(image_bgr, live=live, log=False)
        captured_now = None
        message = report.message
        if (
            report.status in {"empty_gallery", "unknown", "accepted"}
            and report.embedding is not None
        ):
            clash = self._clash(report)
            pose_result = report.results.get("headpose")
            pose_bin = getattr(pose_result, "pose_bin", None)
            if not getattr(report.results.get("lighting"), "can_enrol", True):
                message = MORE_LIGHT
            elif clash is not None:
                message = f"This face is already enrolled as {clash}."
            elif pose_bin is None:
                message = self._ask_for_next()
            elif pose_bin in self._shots:
                message = f"Already have the {pose_bin} view. {self._ask_for_next()}"
            elif pose_bin not in self.poses:
                message = f"The {pose_bin} view is not needed. {self._ask_for_next()}"
            else:
                crop = report.crop
                if crop is not None:
                    self._shots[pose_bin] = (report.embedding, crop)
                    captured_now = pose_bin
                    message = f"Captured the {pose_bin} view. " + (
                        self._ask_for_next() if self.remaining else "All views captured."
                    )
        elif report.status == "no_face":
            message = f"{MESSAGES['no_face']} {self._ask_for_next()}"
        return EnrollStep(
            message=message,
            captured=self.captured,
            remaining=self.remaining,
            just_captured=captured_now,
            can_finish=len(self._shots) >= self.min_poses,
            complete=not self.remaining,
            report=report,
        )

    def _ask_for_next(self) -> str:
        return instruction_for(self.remaining[0]) + "." if self.remaining else ""

    def _clash(self, report: FrameReport) -> str | None:
        """The name of another enrolled person this face already matches, if any."""
        match = report.match
        margin = self.service.config.duplicate_margin
        if (
            match is not None
            and match.label is not None
            and match.score >= (self.service.threshold + margin)
        ):
            return match.label
        return None

    def finish(self) -> list[str]:
        """Save the captured views. Returns the poses saved."""
        import cv2

        if len(self._shots) < self.min_poses:
            raise ServiceError(
                f"capture at least {self.min_poses} view(s) first; have {len(self._shots)}"
            )
        service = self.service
        with service._lock:  # noqa: SLF001
            try:
                service.store.add_person(self.name)
                for pose in self.captured:
                    embedding, crop = self._shots[pose]
                    ok, png = cv2.imencode(".png", crop)
                    if not ok:
                        raise ServiceError("could not encode a face crop")
                    service.store.add_template(
                        self.name, service.model, pose, embedding, png.tobytes()
                    )
            except StoreError as exc:
                if service.store.has_person(self.name) and not service.store.poses(
                    self.name, service.model
                ):
                    service.store.delete_person(self.name)
                raise ServiceError(str(exc)) from exc
            service.store.log_event(
                "enroll",
                "enrolled",
                self.name,
                None,
                f"{service.model}: {', '.join(self.captured)}",
            )
            service.invalidate()
        self.finished = True
        return list(self.captured)


__all__ = [
    "POSE_BINS",
    "EnrollSession",
    "EnrollStep",
    "FaceGuardService",
    "FrameReport",
    "ServiceError",
]
