"""Turning reports and database rows into the text and tables the UI shows. No web code here."""

from __future__ import annotations

import json
import time
from pathlib import Path

from faceguard.app.service import EnrollStep, FrameReport
from faceguard.pose import POSE_BINS
from faceguard.store import Event, Person, Store

RESULT_FILES = (
    ("Recognition (LFW, CFP-FP, AgeDB-30, speed)", "results/recognition/eval/table.md"),
    ("Lighting (faces made too dark or too bright)", "results/lighting/eval/table.md"),
    ("Strangers in the dark, with and without the gate", "results/lighting/dark_gate/table.md"),
    ("Pipeline speed", "results/bench/bench.md"),
)

LIMITS = """
**What these numbers do not say**

* Liveness was checked on one person's recordings. It rejects most photo and screen replays
  from far away and most videos, but it misses some close-up photos and wrongly doubts some real
  faces that move a lot. Treat it as one defence among several, not as a lock.
* The lighting numbers start at an *aligned crop*; in real darkness the face may not be found
  at all, and a fully white (clipped) face cannot be repaired.
* Emotion is a rough guide trained on small web photos.
* The pretrained comparison models (P1, P2) are for research only; their licences forbid
  commercial use.
"""


def status_markdown(report: FrameReport, threshold: float | None = None) -> str:
    """The text under the camera picture: the verdict first, then the details that explain it."""
    lines = [f"### {report.message}"]
    match = report.match
    if match is not None:
        who = match.label or "nobody"
        lines.append(
            f"**Best match:** {who} · score {match.score:.3f}"
            + (f" · threshold {threshold:.2f}" if threshold is not None else "")
        )
    elif report.status == "empty_gallery":
        lines.append("The gallery is empty.")
    live = report.results.get("liveness")
    if live is not None:
        lines.append(
            f"**Liveness:** {live.label} (p_live {live.p_live:.2f}, score {live.score:.2f})"
        )
    pose = report.results.get("headpose")
    if pose is not None:
        p = pose.pose
        lines.append(
            f"**Head:** yaw {p.yaw:+.0f}°, pitch {p.pitch:+.0f}°, roll {p.roll:+.0f}° "
            f"({pose.pose_bin or 'between views'})"
        )
    light = report.results.get("lighting")
    if light is not None:
        lines.append(
            f"**Light:** {light.condition}"
            + (f", fixed with {light.method}" if light.applied else "")
            + f" (brightness {light.before.median:.0f}"
            + (f" → {light.after.median:.0f}" if light.after else "")
            + ")"
        )
    emotion = report.results.get("emotion")
    if emotion is not None:
        lines.append(f"**Emotion:** {emotion.emoji} {emotion.label} ({emotion.confidence:.0%})")
    lines.append(f"*{report.model} · {report.total_ms:.0f} ms*")
    return "\n\n".join(lines)


def stage_rows(report: FrameReport) -> list[list]:
    """One row per stage that ran: name, milliseconds, and what it found."""
    rows = []
    for name, ms in report.timings_ms.items():
        rows.append([name, round(ms, 1), _summary(name, report)])
    return rows


def _summary(name: str, report: FrameReport) -> str:
    result = report.results.get(name)
    if report.stopped_by == name:
        return f"STOPPED: {report.stop_reason}"
    if result is None:
        return "-"
    if name == "frontend":
        box = result.box
        return (
            f"face {box.width}x{box.height} px, detector score {box.score:.2f}, "
            f"{'aligned' if result.aligned is not None else 'no landmarks'}"
        )
    if name == "liveness":
        return f"{result.label}, p_live {result.p_live:.2f}"
    if name == "headpose":
        return f"yaw {result.pose.yaw:+.0f} pitch {result.pose.pitch:+.0f} → {result.pose_bin}"
    if name == "lighting":
        return result.condition + (f" → {result.method}" if result.applied else "")
    if name == "emotion":
        return f"{result.label} {result.confidence:.0%}"
    if name == "recognition":
        return f"{result.model}, {result.vector.shape[0]}-d embedding"
    return str(result)


def enroll_badge(step: EnrollStep) -> tuple[str, str]:
    """Colour status and text for the box while enrolling.

    The recognition label ("nobody enrolled", "unknown 0.05") says nothing useful to a person who
    is adding themselves, so once the face can be read the box says what happens to this view.
    A face that already belongs to somebody keeps its recognition label: that is the problem.
    """
    report = step.report
    if report.embedding is None or report.status == "accepted":
        return report.status, report.label
    if step.just_captured:
        return "captured", f"captured: {step.just_captured}"
    if step.complete:
        return "captured", "all views captured"
    if not getattr(report.results.get("lighting"), "can_enrol", True):
        return "too_dark", "more light needed"
    return "next_view", f"next: {step.remaining[0]}"


def progress_markdown(step: EnrollStep | None, poses: tuple[str, ...] = POSE_BINS) -> str:
    if step is None:
        return "Type a name and press **Start**."
    marks = " ".join(f"{'✅' if pose in step.captured else '⬜'} {pose}" for pose in poses)
    done = (
        "All views captured: press **Finish**."
        if step.complete
        else ("You can press **Finish** now, or capture more views." if step.can_finish else "")
    )
    return "\n\n".join(part for part in (f"### {step.message}", marks, done) if part)


def people_rows(people: list[Person], model: str) -> list[list]:
    rows = []
    for person in people:
        models = ", ".join(f"{m} ({n})" for m, n in sorted(person.templates.items())) or "-"
        rows.append(
            [
                person.name,
                person.templates.get(model, 0),
                models,
                time.strftime("%Y-%m-%d %H:%M", time.localtime(person.created)),
            ]
        )
    return rows


def event_rows(events: list[Event]) -> list[list]:
    return [
        [
            time.strftime("%H:%M:%S", time.localtime(e.time)),
            e.kind,
            e.outcome,
            e.person or "",
            "" if e.score is None else round(e.score, 3),
            e.detail,
        ]
        for e in events
    ]


def benchmark_markdown(root: str | Path = ".") -> str:
    """The saved evaluation tables, or a note on how to make them."""
    root = Path(root)
    parts = []
    for title, rel in RESULT_FILES:
        path = root / rel
        if path.is_file():
            parts.append(f"#### {title}\n\n{path.read_text(encoding='utf-8').strip()}")
    liveness = root / "results/liveness/replay/summary.json"
    if liveness.is_file():
        try:
            from faceguard.eval.liveness import format_table

            table = format_table(json.loads(liveness.read_text(encoding="utf-8")))
            parts.append(f"#### Liveness (recorded sessions)\n\n```\n{table}\n```")
        except (ValueError, KeyError, TypeError):
            pass
    if not parts:
        parts.append(
            "No results yet. Run `faceguard eval recognition`, `faceguard eval lighting` and "
            "`faceguard bench` and reload this tab."
        )
    parts.append(LIMITS.strip())
    return "\n\n".join(parts)


def make_status_line(store: Store, model: str, threshold: float) -> str:
    people = store.people()
    enrolled = sum(1 for p in people if model in p.templates)
    return (
        f"Model **{model}** · threshold **{threshold:.2f}** · {enrolled} of {len(people)} "
        f"people enrolled with this model"
    )
