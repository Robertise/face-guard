"""How fast is the pipeline on this computer, stage by stage?

``faceguard bench`` runs the configured pipeline over your own frames (a folder of pictures or a
video) and reports the time of every stage: mean, median (p50) and slow tail (p95), plus frames
per second for the whole pipeline. The first frames are not counted (models warm up, caches fill).

Frames that stop early (no face, or a stage that stops the run) are counted separately; a stage's
timing only includes the frames on which it ran. Liveness is judged over time, so a still picture
repeated is not a fair liveness test; the speed figures are what this is for.
"""

from __future__ import annotations

import platform
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from faceguard.core import REGISTRY, Frame, Pipeline, load_pipeline_config

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class BenchError(RuntimeError):
    """The benchmark cannot run (no frames, unreadable source)."""


def iter_frames(source: str | Path, limit: int) -> Iterator[np.ndarray]:
    """BGR frames from a folder of pictures (sorted, repeated if there are fewer than ``limit``)
    or from a video file."""
    import cv2

    source = Path(source)
    if source.is_dir():
        paths = sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise BenchError(f"no pictures found in {source}")
        images = [img for img in (cv2.imread(str(p)) for p in paths[:limit]) if img is not None]
        if not images:
            raise BenchError(f"none of the pictures in {source} could be read")
        for i in range(limit):
            yield images[i % len(images)]
    elif source.suffix.lower() in VIDEO_SUFFIXES and source.is_file():
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise BenchError(f"cannot open the video {source}")
        try:
            count = 0
            while count < limit:
                ok, frame = capture.read()
                if not ok:
                    break
                count += 1
                yield frame
            if count == 0:
                raise BenchError(f"the video {source} has no frames")
        finally:
            capture.release()
    else:
        raise BenchError(f"{source} is neither a folder of pictures nor a video file")


def check_source(source: str | Path) -> None:
    """Fail early, before any model is loaded, when ``source`` cannot be a frame source."""
    source = Path(source)
    if source.is_dir():
        return
    if source.is_file() and source.suffix.lower() in VIDEO_SUFFIXES:
        return
    raise BenchError(f"{source} is neither a folder of pictures nor a video file")


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def bench_pipeline(
    pipeline: Pipeline,
    frames: Iterator[np.ndarray],
    warmup: int = 5,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Run ``frames`` through ``pipeline`` and summarise the timings."""
    per_stage: dict[str, list[float]] = {}
    totals: list[float] = []
    stopped: dict[str, int] = {}
    seen = 0
    for i, image in enumerate(frames):
        start = clock()
        ctx = pipeline.run(Frame(image=image, timestamp=start))
        wall = (clock() - start) * 1000.0
        if i < warmup:
            continue
        seen += 1
        totals.append(wall)
        for name, ms in ctx.timings_ms.items():
            per_stage.setdefault(name, []).append(ms)
        if ctx.stop is not None:
            key = f"{ctx.stop.stage}:{ctx.stop.reason}"
            stopped[key] = stopped.get(key, 0) + 1
    if not totals:
        raise BenchError("no frames were timed; use more frames or a smaller --warmup")
    total = _stats(totals)
    return {
        "frames": seen,
        "stages": {name: _stats(v) for name, v in per_stage.items()},
        "pipeline": total,
        "fps": 1000.0 / total["mean_ms"],
        "stopped_early": stopped,
    }


def run_bench(
    source: str | Path,
    config_path: str | Path,
    *,
    frames: int = 200,
    warmup: int = 5,
    threads: int = 1,
    models_dir: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Build the pipeline from ``config_path`` and time it on ``source``."""
    import faceguard.stages  # noqa: F401  (registers the stage types)

    check_source(source)
    config = load_pipeline_config(config_path)
    stages = []
    for spec in config.stages:
        if not spec.enabled:
            continue
        params = dict(spec.params)
        if spec.use in {"liveness", "lighting", "emotion", "recognition"}:
            params.setdefault("threads", threads)
        if models_dir is not None:
            params.setdefault("models_dir", str(models_dir))
        stages.append(REGISTRY.build(spec.use, spec.name, params))
    pipeline = Pipeline(stages)
    if progress:
        progress(f"timing {len(stages)} stages on {source} (threads {threads})")
    result = bench_pipeline(iter_frames(source, frames + warmup), pipeline, warmup)
    result["machine"] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "threads": threads,
    }
    result["config"] = str(config_path)
    return result


def format_bench(result: dict) -> str:
    lines = ["| stage | frames | mean ms | p50 ms | p95 ms |", "|---|---|---|---|---|"]
    for name, s in result["stages"].items():
        lines.append(
            f"| {name} | {s['n']} | {s['mean_ms']:.1f} | {s['p50_ms']:.1f} | {s['p95_ms']:.1f} |"
        )
    p = result["pipeline"]
    lines.append(
        f"| **whole pipeline** | {p['n']} | {p['mean_ms']:.1f} | {p['p50_ms']:.1f} | "
        f"{p['p95_ms']:.1f} |"
    )
    lines.append("")
    lines.append(
        f"{result['fps']:.1f} frames per second on {result['machine']['threads']} thread(s)."
    )
    if result["stopped_early"]:
        stopped = ", ".join(f"{k} x{v}" for k, v in sorted(result["stopped_early"].items()))
        lines.append(f"Runs that ended early: {stopped}.")
    return "\n".join(lines)
