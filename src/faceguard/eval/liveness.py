"""Replay recorded webcam sessions through the front-end and liveness stages and score them.

The recordings (``data/liveness_capture``) hold, per session, short clips of real faces and of
spoofs (a photo held close or far, a video on a screen), saved frame by frame with a timestamp.
Replaying them with those timestamps feeds the smoother exactly as a live camera would, so the
numbers describe what a user sees: the Real/Fake label, not just the network's raw score.

The scoring follows the rules of the legacy offline evaluation, so old and new results compare:

* the first second of every clip is a warm-up and is not scored;
* the rest is cut into one-second windows; a window counts as Real when at least half of its
  frames are labelled Real (frames with no face count as not Real);
* a clip scores the share of its windows that match its true label;
* the targets are 0.95 for real clips and 0.90 for spoof clips;
* flips per minute counts changes between Real and not Real, a measure of flicker.

The functions that score are pure (no camera, no model) so tests can feed them made-up records.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from faceguard import assets
from faceguard.core import REGISTRY, Context, Frame, load_pipeline_config

WARMUP_S = 1.0
WINDOW_S = 1.0
TARGET_REAL = 0.95
TARGET_SPOOF = 0.90
MANIFEST_COLUMNS = ("person", "session", "scenario", "label", "frame_idx", "t", "file")
NO_FACE = "No face"
REAL = "Real"


class EvalError(RuntimeError):
    """The recordings or the options cannot be evaluated."""


@dataclass(frozen=True, slots=True)
class Recording:
    """One recorded frame: who, which clip, its true label, when, and where the image is."""

    person: str
    session: str
    scenario: str
    label: str  # "real" or "spoof"
    frame_idx: int
    t: float
    path: Path


@dataclass(frozen=True, slots=True)
class FrameRecord:
    """What the pipeline answered for one recorded frame."""

    person: str
    session: str
    scenario: str
    label: str
    frame_idx: int
    t: float
    state: str  # Real, Fake, Checking, Move closer, Move back, or "No face"
    box: tuple[int, int, int, int] | None = None
    p_live: float | None = None
    raw_is_real: bool | None = None
    gate: str | None = None
    ms_frontend: float = 0.0
    ms_liveness: float = 0.0


# --- reading the recordings -------------------------------------------------------------------


def load_recordings(data_dir: Path) -> list[Recording]:
    """Read every ``manifest.csv`` under ``data_dir``, sorted by clip and time."""
    manifests = sorted(data_dir.rglob("manifest.csv"))
    if not manifests:
        raise EvalError(f"no manifest.csv found under {data_dir}")
    recordings: list[Recording] = []
    for manifest in manifests:
        with manifest.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in MANIFEST_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise EvalError(f"{manifest}: missing columns {', '.join(missing)}")
            for row in reader:
                if row["label"] not in ("real", "spoof"):
                    raise EvalError(
                        f"{manifest}: label must be real or spoof, got {row['label']!r}"
                    )
                recordings.append(
                    Recording(
                        person=row["person"],
                        session=row["session"],
                        scenario=row["scenario"],
                        label=row["label"],
                        frame_idx=int(row["frame_idx"]),
                        t=float(row["t"]),
                        path=data_dir / row["file"],
                    )
                )
    recordings.sort(key=lambda r: (r.person, r.session, r.scenario, r.t, r.frame_idx))
    return recordings


def group_clips(recordings: Iterable[Recording]) -> dict[tuple[str, str, str], list[Recording]]:
    """Split recordings into clips keyed by (person, session, scenario), keeping time order."""
    clips: dict[tuple[str, str, str], list[Recording]] = defaultdict(list)
    for rec in recordings:
        clips[(rec.person, rec.session, rec.scenario)].append(rec)
    return dict(clips)


# --- replaying them ---------------------------------------------------------------------------


def _simulate_jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    import cv2

    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise EvalError("JPEG encoding failed")
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def replay_clip(
    clip: Sequence[Recording],
    frontend: Any,
    liveness: Any,
    *,
    jpeg_quality: int = 0,
    read_image: Callable[[Path], np.ndarray | None] | None = None,
) -> list[FrameRecord]:
    """Run one clip through ``frontend`` then ``liveness``, frame by frame, in time order.

    ``frontend`` and ``liveness`` are the two stages (anything with ``run(ctx)``; the liveness
    one also needs ``reset`` and ``observe_absence``). Frames whose image file is missing are
    skipped. ``jpeg_quality`` above 0 re-compresses each frame first, as a browser camera would.
    """
    if read_image is None:
        import cv2

        def read_image(path: Path) -> np.ndarray | None:
            return cv2.imread(str(path))

    liveness.reset()
    records: list[FrameRecord] = []
    for rec in clip:
        image = read_image(rec.path)
        if image is None:
            continue
        if jpeg_quality > 0:
            image = _simulate_jpeg(image, jpeg_quality)
        # Frame.timestamp 0.0 means "not set", so a frame at exactly t=0 is nudged.
        ctx = Context(frame=Frame(image=image, timestamp=max(rec.t, 1e-6)))
        base = {
            "person": rec.person,
            "session": rec.session,
            "scenario": rec.scenario,
            "label": rec.label,
            "frame_idx": rec.frame_idx,
            "t": rec.t,
        }

        start = time.perf_counter()
        front = frontend.run(ctx)
        ms_front = (time.perf_counter() - start) * 1000
        if front.result is None:
            liveness.observe_absence(ctx.frame.timestamp)
            records.append(FrameRecord(**base, state=NO_FACE, ms_frontend=ms_front))
            continue

        ctx.results["frontend"] = front.result
        start = time.perf_counter()
        out = liveness.run(ctx)
        ms_live = (time.perf_counter() - start) * 1000
        box = tuple(int(v) for v in front.result.box.as_xywh())
        if out.result is None:  # the crop fell outside the frame
            records.append(
                FrameRecord(
                    **base, state=NO_FACE, box=box, ms_frontend=ms_front, ms_liveness=ms_live
                )
            )
            continue
        result = out.result
        records.append(
            FrameRecord(
                **base,
                state=result.label,
                box=box,
                p_live=float(result.p_live),
                raw_is_real=bool(result.raw_is_real),
                gate=str(getattr(result.gate, "value", result.gate)),
                ms_frontend=ms_front,
                ms_liveness=ms_live,
            )
        )
    return records


# --- scoring (pure) ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClipScore:
    """Scores of one clip. ``windows`` and ``correct_windows`` give the headline number."""

    frames: int  # frames replayed
    scored_frames: int  # frames after the warm-up
    no_face_frames: int  # scored frames without a face
    windows: int
    correct_windows: int
    flips: int
    duration_s: float  # time covered by the scored frames
    raw_correct_frames: int  # scored frames where the single-frame decision was right
    first_real_s: float | None  # seconds from the clip start to the first Real frame
    gated_frames: int = 0  # scored frames turned away by the face-size gate (too far or too close)


def score_clip(
    records: Sequence[FrameRecord], warmup_s: float = WARMUP_S, window_s: float = WINDOW_S
) -> ClipScore:
    """Score one clip (records of a single person, session and scenario, in time order)."""
    if not records:
        raise ValueError("a clip needs at least one record")
    label = records[0].label
    want_real = label == "real"
    scored = [r for r in records if r.t >= warmup_s]

    windows: dict[int, list[bool]] = defaultdict(list)
    for r in scored:
        windows[math.floor(r.t / window_s)].append(r.state == REAL)
    correct = sum(
        1 for states in windows.values() if (sum(states) / len(states) >= 0.5) == want_real
    )

    flips = sum(
        1
        for a, b in zip(scored, scored[1:], strict=False)
        if (a.state == REAL) != (b.state == REAL)
    )
    duration = scored[-1].t - scored[0].t if len(scored) > 1 else 0.0
    raw_correct = sum(1 for r in scored if bool(r.raw_is_real) == want_real)
    first_real = next((r.t - records[0].t for r in records if r.state == REAL), None)
    return ClipScore(
        frames=len(records),
        scored_frames=len(scored),
        no_face_frames=sum(1 for r in scored if r.state == NO_FACE),
        windows=len(windows),
        correct_windows=correct,
        flips=flips,
        duration_s=duration,
        raw_correct_frames=raw_correct,
        first_real_s=first_real,
        gated_frames=sum(1 for r in scored if r.gate not in (None, "ok")),
    )


def _ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summarise(records: Iterable[FrameRecord]) -> dict[str, Any]:
    """Score every clip and combine them per scenario and overall.

    A scenario meets its target when its window score reaches 0.95 (real) or 0.90 (spoof). The
    overall ``meets_targets`` is true only when every scenario does.
    """
    clips: dict[tuple[str, str, str], list[FrameRecord]] = defaultdict(list)
    for rec in records:
        clips[(rec.person, rec.session, rec.scenario)].append(rec)

    by_scenario: dict[str, list[tuple[tuple[str, str, str], list[FrameRecord], ClipScore]]] = (
        defaultdict(list)
    )
    clip_rows = []
    for key, clip in sorted(clips.items()):
        clip.sort(key=lambda r: r.t)
        score = score_clip(clip)
        by_scenario[key[2]].append((key, clip, score))
        clip_rows.append(
            {
                "person": key[0],
                "session": key[1],
                "scenario": key[2],
                "label": clip[0].label,
                "window_score": _ratio(score.correct_windows, score.windows),
                **{k: v for k, v in asdict(score).items()},
            }
        )

    scenarios: dict[str, Any] = {}
    for name, items in sorted(by_scenario.items()):
        label = items[0][1][0].label
        scores = [s for _, _, s in items]
        windows = sum(s.windows for s in scores)
        correct = sum(s.correct_windows for s in scores)
        scored = sum(s.scored_frames for s in scores)
        minutes = sum(s.duration_s for s in scores) / 60
        window_score = _ratio(correct, windows)
        target = TARGET_REAL if label == "real" else TARGET_SPOOF
        first_real = [s.first_real_s for s in scores if s.first_real_s is not None]
        frames = [r for _, clip, _ in items for r in clip]
        scenarios[name] = {
            "label": label,
            "score_name": "real_accept" if label == "real" else "spoof_reject",
            "window_score": window_score,
            "target": target,
            "meets_target": window_score is not None and window_score >= target,
            "clips": len(items),
            "windows": windows,
            "frames": sum(s.frames for s in scores),
            "no_face_rate": _ratio(sum(s.no_face_frames for s in scores), scored),
            "gated_rate": _ratio(sum(s.gated_frames for s in scores), scored),
            "raw_frame_accuracy": _ratio(sum(s.raw_correct_frames for s in scores), scored),
            "flips_per_min": round(sum(s.flips for s in scores) / minutes, 2) if minutes else None,
            "median_first_real_s": round(statistics.median(first_real), 2) if first_real else None,
            "clips_never_real": sum(1 for s in scores if s.first_real_s is None),
            "median_ms_frontend": _median([r.ms_frontend for r in frames]),
            "median_ms_liveness": _median([r.ms_liveness for r in frames if r.p_live is not None]),
        }

    return {
        "meets_targets": bool(scenarios) and all(s["meets_target"] for s in scenarios.values()),
        "scenarios": scenarios,
        "clips": clip_rows,
    }


def _median(values: Sequence[float]) -> float | None:
    return round(statistics.median(values), 2) if values else None


# --- comparison with the legacy evaluation ----------------------------------------------------


def read_legacy_rows(path: Path, column: str) -> dict[tuple[str, str, str, int], dict[str, Any]]:
    """Read a legacy ``frames.csv``: per frame the face box and the live probability."""
    rows: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        needed = {"person", "session", "scenario", "frame_idx", "face_x", "face_y", column}
        missing = needed - set(reader.fieldnames or [])
        if missing:
            raise EvalError(f"{path}: missing columns {', '.join(sorted(missing))}")
        for row in reader:
            has_face = row[column] != ""
            box = (
                tuple(int(row[k]) for k in ("face_x", "face_y", "face_w", "face_h"))
                if has_face and row.get("face_w", "") != ""
                else None
            )
            rows[(row["person"], row["session"], row["scenario"], int(row["frame_idx"]))] = {
                "p": float(row[column]) if has_face else None,
                "box": box,
            }
    return rows


def compare_with_legacy(
    records: Iterable[FrameRecord],
    legacy: Mapping[tuple[str, str, str, int], Mapping[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """Compare per-frame results with a legacy run on the frames both have.

    Reports how often the two agree that a face is present, how far the face boxes and the live
    probabilities are apart, and how often the single-frame decision at ``threshold`` is the same.
    """
    both = only_new = only_legacy = neither = unmatched = 0
    p_diffs: list[float] = []
    box_diffs: list[int] = []
    same_decision = 0
    for rec in records:
        old = legacy.get((rec.person, rec.session, rec.scenario, rec.frame_idx))
        if old is None:
            unmatched += 1
            continue
        new_face = rec.p_live is not None
        old_face = old["p"] is not None
        if new_face and old_face:
            both += 1
            p_diffs.append(abs(rec.p_live - old["p"]))
            same_decision += (rec.p_live >= threshold) == (old["p"] >= threshold)
            if rec.box is not None and old["box"] is not None:
                box_diffs.append(max(abs(a - b) for a, b in zip(rec.box, old["box"], strict=True)))
        elif new_face:
            only_new += 1
        elif old_face:
            only_legacy += 1
        else:
            neither += 1
    return {
        "frames_matched": both + only_new + only_legacy + neither,
        "frames_not_in_legacy": unmatched,
        "face_in_both": both,
        "face_only_in_new": only_new,
        "face_only_in_legacy": only_legacy,
        "no_face_in_both": neither,
        "max_box_diff_px": max(box_diffs) if box_diffs else None,
        "p_live_diff_median": round(float(np.median(p_diffs)), 5) if p_diffs else None,
        "p_live_diff_p95": round(float(np.percentile(p_diffs, 95)), 5) if p_diffs else None,
        "p_live_diff_max": round(max(p_diffs), 5) if p_diffs else None,
        "decisions_agree": same_decision,
        "decisions_compared": both,
    }


# --- the command ------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def build_stages(config_path: Path | None, models_dir: Path | None) -> tuple[Any, Any]:
    """Build the front-end and liveness stages, with the parameters from the pipeline config.

    The face alignment is switched off for the front-end: this evaluation does not use it.
    """
    params: dict[str, dict[str, Any]] = {"frontend": {}, "liveness": {}}
    if config_path is not None and config_path.is_file():
        for spec in load_pipeline_config(config_path).stages:
            if spec.enabled and spec.use in params:
                params[spec.use] = dict(spec.params)
    params["frontend"].setdefault("align", False)
    if models_dir is not None:
        for kind in params:
            params[kind]["models_dir"] = str(models_dir)
    frontend = REGISTRY.build("frontend", "frontend", params["frontend"])
    liveness = REGISTRY.build("liveness", "liveness", params["liveness"])
    return frontend, liveness


FRAME_COLUMNS = (
    "person",
    "session",
    "scenario",
    "label",
    "frame_idx",
    "t",
    "state",
    "face_x",
    "face_y",
    "face_w",
    "face_h",
    "p_live",
    "raw_is_real",
    "gate",
    "ms_frontend",
    "ms_liveness",
)


def write_frames_csv(path: Path, records: Iterable[FrameRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FRAME_COLUMNS)
        for r in records:
            box = r.box or ("", "", "", "")
            writer.writerow(
                [
                    r.person,
                    r.session,
                    r.scenario,
                    r.label,
                    r.frame_idx,
                    f"{r.t:.3f}",
                    r.state,
                    *box,
                    "" if r.p_live is None else f"{r.p_live:.6f}",
                    "" if r.raw_is_real is None else int(r.raw_is_real),
                    r.gate or "",
                    f"{r.ms_frontend:.2f}",
                    f"{r.ms_liveness:.2f}",
                ]
            )


def run_eval(
    data_dir: Path,
    out_dir: Path,
    *,
    config_path: Path | None = None,
    models_dir: Path | None = None,
    legacy_csv: Path | None = None,
    legacy_column: str = "p_run3",
    jpeg_quality: int = 0,
    max_frames: int | None = None,
    frontend: Any = None,
    liveness: Any = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Replay all clips under ``data_dir`` and write frames.csv, summary.json and meta.json.

    ``frontend`` and ``liveness`` can be passed in (tests do); otherwise they are built from the
    pipeline config and the models folder. Returns the summary dictionary.
    """
    say = progress or (lambda _msg: None)
    recordings = load_recordings(data_dir)
    clips = group_clips(recordings)
    if max_frames is not None:
        clips = {key: clip[:max_frames] for key, clip in clips.items()}
    built_here = frontend is None or liveness is None
    if built_here:
        frontend, liveness = build_stages(config_path, models_dir)

    started = time.perf_counter()
    records: list[FrameRecord] = []
    skipped_clips = 0
    try:
        for (_person, session, scenario), clip in clips.items():
            replayed = replay_clip(clip, frontend, liveness, jpeg_quality=jpeg_quality)
            if not replayed:
                skipped_clips += 1
                say(f"skipped {session}/{scenario}: no image files found")
                continue
            records.extend(replayed)
            say(f"{session}/{scenario}: {len(replayed)} frames")
    finally:
        if built_here and hasattr(frontend, "close"):
            frontend.close()
    if not records:
        raise EvalError(f"none of the recorded image files could be read under {data_dir}")

    summary = summarise(records)
    summary["frames"] = len(records)
    summary["skipped_clips"] = skipped_clips
    threshold = float(getattr(liveness, "threshold", 0.1678))
    if legacy_csv is not None:
        legacy = read_legacy_rows(legacy_csv, legacy_column)
        summary["legacy_comparison"] = {
            "file": str(legacy_csv),
            "column": legacy_column,
            "threshold": threshold,
            **compare_with_legacy(records, legacy, threshold),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_frames_csv(out_dir / "frames.csv", records)
    onnx = assets.models_dir(models_dir) / "liveness.onnx"
    meta = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_dir": str(data_dir),
        "frames": len(records),
        "jpeg_quality": jpeg_quality,
        "max_frames_per_clip": max_frames,
        "threshold": threshold,
        "warmup_s": WARMUP_S,
        "window_s": WINDOW_S,
        "liveness_onnx_sha256": _sha256(onnx) if onnx.is_file() else None,
        "versions": {
            name: _version(name) for name in ("faceguard", "mediapipe", "onnxruntime", "numpy")
        },
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def weak_clips(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Clips whose own window score is below their scenario's target, worst first.

    A scenario can fail because of one or two clips (one session, one lighting); listing them
    shows whether the weakness is general or specific.
    """
    weak = []
    for clip in summary["clips"]:
        target = TARGET_REAL if clip["label"] == "real" else TARGET_SPOOF
        score = clip["window_score"]
        if score is not None and score < target:
            weak.append({**clip, "target": target})
    return sorted(weak, key=lambda c: c["window_score"])


def format_table(summary: Mapping[str, Any]) -> str:
    """The per-scenario results as a small text table for the console."""
    header = (
        f"{'scenario':<20}{'score':>8}{'target':>8}{'ok':>4}{'raw acc':>9}{'gated':>7}"
        f"{'flips/min':>11}{'first real':>12}{'ms front':>10}{'ms live':>9}"
    )
    lines = [header, "-" * len(header)]

    def fmt(value: Any, spec: str = ".3f") -> str:
        return "-" if value is None else format(value, spec)

    for name, s in summary["scenarios"].items():
        lines.append(
            f"{name:<20}{fmt(s['window_score']):>8}{s['target']:>8.2f}"
            f"{'yes' if s['meets_target'] else 'NO':>4}{fmt(s['raw_frame_accuracy']):>9}"
            f"{fmt(s['gated_rate'], '.2f'):>7}{fmt(s['flips_per_min'], '.1f'):>11}"
            f"{fmt(s['median_first_real_s'], '.2f'):>12}"
            f"{fmt(s['median_ms_frontend'], '.1f'):>10}{fmt(s['median_ms_liveness'], '.1f'):>9}"
        )
    weak = weak_clips(summary)
    if weak:
        lines.append("")
        lines.append("clips below their target:")
        for clip in weak:
            lines.append(
                f"  {clip['session']}  {clip['scenario']:<18}{clip['window_score']:.3f}"
                f" (target {clip['target']:.2f})"
            )
    return "\n".join(lines)
