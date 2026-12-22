"""`faceguard eval recognition`: score every recognizer on the same tests and write one table.

What is measured, and why each test exists:

* **Benchmarks** (LFW, CFP-FP, AgeDB-30 ``.bin`` files): the standard verification numbers. The
  photos are already aligned, so this isolates the model itself.
* **End-to-end LFW**: the raw LFW photos go through *our* detector and 5-point alignment before the
  model sees them. The gap to the benchmark score is what our alignment costs. It also gives the
  all-pairs true-accept rate at a false-accept rate of 1e-3 and the cosine threshold for that
  operating point, which the matching stage uses.
* **Course set**: the 64 x 64 photos of the original course project, with its labelled pairs. A
  low-resolution, unaligned test, and the one the old recognizer was built for.
* **Low-resolution sweep**: the end-to-end LFW crops shrunk to 56, 40 and 28 pixels and enlarged
  again, to see how fast each model degrades on webcam-quality input.
* **Cost**: file size and CPU time per face at one thread, the number that decides whether a model
  can run live on a laptop.

Everything takes an embedder (see :mod:`faceguard.recognition.embedders`), so the same code scores
our ONNX models, the pretrained ones and test doubles.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from faceguard.eval import benchmarks as bm
from faceguard.eval import verification as ver
from faceguard.recognition.embedders import (
    Embedder,
    OnnxEmbedder,
    embed_images,
    l2_normalize,
)

Aligner = Callable[[np.ndarray], "np.ndarray | None"]  # BGR image -> aligned RGB 112 crop or None
LOWRES_SIZES = (56, 40, 28)
LOWRES_PAIRS = 1200  # the sweep uses the first 1,200 LFW pairs (two folds) to stay affordable


class EvalError(RuntimeError):
    """The evaluation cannot run (missing data, bad arguments)."""


# ── LFW (raw photos, official pairs) ─────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class LfwData:
    paths: list[Path]  # every photo in lfw_funneled, sorted
    names: list[str]  # identity of each photo
    pairs: np.ndarray  # (P, 2) indices into ``paths``
    same: np.ndarray  # (P,) bool


def load_lfw(root: str | Path) -> LfwData:
    """Read ``<root>/lfw_funneled`` and the official 10-fold ``<root>/pairs.txt``."""
    root = Path(root)
    images_dir, pairs_file = root / "lfw_funneled", root / "pairs.txt"
    if not images_dir.is_dir() or not pairs_file.is_file():
        raise EvalError(f"expected lfw_funneled/ and pairs.txt under {root}")
    paths = sorted(p for p in images_dir.glob("*/*.jpg"))
    index = {(p.parent.name, int(p.stem.rsplit("_", 1)[1])): i for i, p in enumerate(paths)}
    lines = pairs_file.read_text().splitlines()[1:]  # first line: "10 300"
    pairs, same = [], []
    for line in lines:
        parts = line.split()
        try:
            if len(parts) == 3:
                a, b, flag = (parts[0], int(parts[1])), (parts[0], int(parts[2])), True
            elif len(parts) == 4:
                a, b, flag = (parts[0], int(parts[1])), (parts[2], int(parts[3])), False
            else:
                continue
            pairs.append((index[a], index[b]))
        except (KeyError, ValueError) as exc:
            raise EvalError(
                f"pairs.txt names a photo that is not in lfw_funneled: {line!r}"
            ) from exc
        same.append(flag)
    if not pairs:
        raise EvalError(f"no pairs found in {pairs_file}")
    return LfwData(paths, [p.parent.name for p in paths], np.asarray(pairs), np.asarray(same))


def compute_crops(
    paths: list[Path],
    aligner: Aligner,
    cache: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Aligned RGB crops for ``paths`` (zeros where no face) and a mask of the ones that worked."""
    import cv2

    if cache is not None and cache.is_file():
        with np.load(cache) as data:
            if len(data["ok"]) == len(paths):
                return data["crops"], data["ok"]
    crops = np.zeros((len(paths), 112, 112, 3), dtype=np.uint8)
    ok = np.zeros(len(paths), dtype=bool)
    for i, path in enumerate(paths):
        image = cv2.imread(str(path))
        aligned = aligner(image) if image is not None else None
        if aligned is not None:
            crops[i], ok[i] = aligned, True
        if progress and (i + 1) % 1000 == 0:
            progress(f"aligned {i + 1}/{len(paths)} photos ({int(ok[: i + 1].sum())} with a face)")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, crops=crops, ok=ok)
    return crops, ok


def default_aligner(models_dir: str | Path | None = None) -> tuple[Aligner, Callable[[], None]]:
    """Our own front-end (MediaPipe detector, landmarks, 5-point alignment) as an aligner."""
    from faceguard.core import Context, Frame
    from faceguard.stages.frontend import FaceFrontEnd

    front = FaceFrontEnd(models_dir=models_dir, align=True)

    def align(image_bgr: np.ndarray) -> np.ndarray | None:
        out = front.run(Context(frame=Frame(image=image_bgr)))
        result = out.result
        if result is None or result.aligned is None:
            return None
        return np.ascontiguousarray(result.aligned[:, :, ::-1])

    return align, front.close


def _operating_points(
    emb: np.ndarray, lfw: LfwData, ok: np.ndarray, fars: tuple[float, ...] = (1e-3, 1e-4)
) -> dict:
    """10-fold pair accuracy, plus the true-accept rate and the cosine at fixed false-accept rates
    over every possible pair of photos (about 87 million)."""
    detected = np.nonzero(ok)[0]
    a, b = lfw.pairs[:, 0], lfw.pairs[:, 1]
    both = ok[a] & ok[b]
    sims = np.where(both, np.sum(emb[a] * emb[b], axis=1), -1.0)  # a missing face never matches
    strict = ver.kfold_accuracy(sims, lfw.same)
    ids = np.unique(lfw.names, return_inverse=True)[1]
    pos_hist, neg_hist = ver.all_pairs_histograms(emb[detected], ids[detected])
    return {
        "accuracy": strict.accuracy,
        "accuracy_std": strict.std,
        "threshold": strict.threshold,
        "tar_at_far_all_pairs": {
            str(k): v for k, v in ver.tar_at_far_from_histograms(pos_hist, neg_hist, fars).items()
        },
        "threshold_at_far": {
            str(k): v for k, v in ver.thresholds_at_far_from_histograms(neg_hist, fars).items()
        },
    }


def score_lfw_end_to_end(
    embedder: Embedder, lfw: LfwData, crops: np.ndarray, ok: np.ndarray, flip: bool = True
) -> dict:
    """Pair accuracy with our own alignment, and the all-pairs operating points.

    With ``flip`` the main numbers use the mirrored-image trick, as the published benchmark numbers
    do. The app embeds one view only, so ``single_view`` holds the same numbers without the trick;
    the thresholds the app ships come from there.
    """
    detected = np.nonzero(ok)[0]
    if len(detected) == 0:
        raise EvalError("no face was found in any LFW photo; is the front-end working?")
    found = list(crops[detected])
    plain = embed_images(embedder, found, flip=False)

    def spread(vectors: np.ndarray) -> np.ndarray:
        out = np.zeros((len(crops), vectors.shape[1]), dtype=np.float32)
        out[detected] = vectors
        return out

    single = _operating_points(spread(plain), lfw, ok)
    main = single
    if flip:
        mirrored = embed_images(embedder, [c[:, ::-1] for c in found], flip=False)
        main = _operating_points(spread(l2_normalize(plain + mirrored)), lfw, ok)
    both = ok[lfw.pairs[:, 0]] & ok[lfw.pairs[:, 1]]
    return {
        "pairs": len(lfw.same),
        "detection_rate": float(ok.mean()),
        "pairs_with_both_faces": float(both.mean()),
        **main,
        "single_view": single,
    }


def degrade(crops: np.ndarray, side: int) -> np.ndarray:
    """Shrink each crop to ``side`` pixels and enlarge it again, as a poor camera would."""
    import cv2

    out = np.empty_like(crops)
    for i, crop in enumerate(crops):
        small = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
        out[i] = cv2.resize(small, (112, 112), interpolation=cv2.INTER_LINEAR)
    return out


def score_lowres(
    embedder: Embedder, lfw: LfwData, crops: np.ndarray, ok: np.ndarray, sizes=LOWRES_SIZES
) -> dict:
    """Accuracy on the first pairs at full size and at each reduced size (same pairs each time)."""
    pairs = lfw.pairs[:LOWRES_PAIRS]
    same = lfw.same[:LOWRES_PAIRS]
    both = ok[pairs[:, 0]] & ok[pairs[:, 1]]
    flat = pairs.reshape(-1)
    result = {}
    for side in (112, *sizes):
        images = crops[flat] if side == 112 else degrade(crops[flat], side)
        emb = embed_images(embedder, list(images), flip=False)
        sims = np.where(both, np.sum(emb[0::2] * emb[1::2], axis=1), -1.0)
        result[str(side)] = ver.kfold_accuracy(sims, same).accuracy
    return result


# ── the course set ───────────────────────────────────────────────────────────────────────


def score_course_set(embedder: Embedder, root: str | Path, flip: bool = True) -> dict:
    """The original project's labelled verification pairs (64 x 64 photos, not aligned)."""
    import cv2

    root = Path(root)
    pairs_file = root / "verification_pairs_val.txt"
    if not pairs_file.is_file():
        raise EvalError(f"{pairs_file} not found")
    rows = [line.split() for line in pairs_file.read_text().splitlines() if line.strip()]
    names = sorted({n for r in rows for n in r[:2]})
    index = {n: i for i, n in enumerate(names)}
    images = []
    for name in names:
        image = cv2.imread(str(root / name))
        if image is None:
            raise EvalError(f"cannot read {root / name}")
        image = cv2.resize(image, (112, 112), interpolation=cv2.INTER_CUBIC)
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    emb = embed_images(embedder, images, flip=flip)
    a = np.array([index[r[0]] for r in rows])
    b = np.array([index[r[1]] for r in rows])
    same = np.array([r[2] == "1" for r in rows])
    sims = np.sum(emb[a] * emb[b], axis=1)
    pos, neg = sims[same], sims[~same]
    fold = ver.kfold_accuracy(sims, same)
    return {
        "pairs": len(rows),
        "accuracy": fold.accuracy,
        "auc": ver.auc(pos, neg),
        "eer": ver.eer(pos, neg),
        "tar_at_far": {str(k): v for k, v in ver.tar_at_far(pos, neg, (1e-2, 1e-3)).items()},
    }


# ── cost ─────────────────────────────────────────────────────────────────────────────────


def measure_latency(embedder: Embedder, runs: int = 30, warmup: int = 5) -> dict:
    """Median and 95th-percentile milliseconds to embed one face (batch of 1)."""
    rng = np.random.default_rng(0)
    crop = rng.integers(0, 256, size=(1, 112, 112, 3), dtype=np.uint8)
    for _ in range(warmup):
        embedder(crop)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        embedder(crop)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {"median_ms": statistics.median(times), "p95_ms": times[int(0.95 * (len(times) - 1))]}


# ── driver ───────────────────────────────────────────────────────────────────────────────


def legacy_embedder() -> Embedder:
    """The old project's recognizer (method3) as an embedder, if the legacy code is importable."""
    try:
        from faceguard.redteam.target.legacy import LegacyRecognizer
    except ImportError as exc:
        raise EvalError(f"the legacy recognizer needs torch and the red-team extra: {exc}") from exc
    recognizer = LegacyRecognizer()

    def embed(batch_rgb: np.ndarray) -> np.ndarray:
        out = [
            recognizer.extract_embedding(np.ascontiguousarray(img[:, :, ::-1])) for img in batch_rgb
        ]
        out = np.asarray(out, dtype=np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

    return embed


def evaluate_models(
    embedders: Mapping[str, Embedder],
    *,
    bins_dir: str | Path | None = None,
    lfw_dir: str | Path | None = None,
    course_dir: str | Path | None = None,
    aligner: Aligner | None = None,
    out_dir: str | Path,
    model_files: Mapping[str, Path] | None = None,
    flip: bool = True,
    max_photos: int | None = None,
    progress: Callable[[str], None] = print,
) -> dict:
    """Run every test that has its data on every model; return and save the results."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    benches = [bm.load_benchmark(f) for f in bm.find_benchmarks(bins_dir)] if bins_dir else []
    if bins_dir and not benches:
        progress(f"warning: no benchmark .bin files in {bins_dir}")

    lfw = crops = ok = None
    if lfw_dir and aligner is not None:
        lfw = load_lfw(lfw_dir)
        if max_photos:  # quick test: keep the pairs whose photos are among the first max_photos
            keep = np.zeros(len(lfw.paths), dtype=bool)
            keep[:max_photos] = True
            pair_ok = keep[lfw.pairs[:, 0]] & keep[lfw.pairs[:, 1]]
            lfw = LfwData(
                lfw.paths[:max_photos],
                lfw.names[:max_photos],
                lfw.pairs[pair_ok],
                lfw.same[pair_ok],
            )
        progress(f"LFW: aligning {len(lfw.paths)} photos with our front-end")
        crops, ok = compute_crops(lfw.paths, aligner, out / "cache" / "lfw_crops.npz", progress)
        progress(f"LFW: faces found in {int(ok.sum())} of {len(ok)} photos")
    elif lfw_dir:
        progress("warning: no aligner given, skipping end-to-end LFW")

    results: dict = {"models": {}, "flip": flip}
    for name, embedder in embedders.items():
        progress(f"== {name}")
        row: dict = {}
        if name in (model_files or {}):
            row["file_mb"] = round(model_files[name].stat().st_size / 1e6, 1)
        timed = embedder
        if isinstance(embedder, OnnxEmbedder):  # time one thread, however many score
            timed = OnnxEmbedder(embedder.path, threads=1)
        row["latency_1_thread"] = measure_latency(timed)
        if benches:
            row["benchmarks"] = {b.name: bm.score_benchmark(embedder, b, flip) for b in benches}
        if lfw is not None:
            row["lfw_end_to_end"] = score_lfw_end_to_end(embedder, lfw, crops, ok, flip)
            if len(lfw.same) >= LOWRES_PAIRS:
                row["lowres_accuracy"] = score_lowres(embedder, lfw, crops, ok)
        if course_dir:
            row["course_set"] = score_course_set(embedder, course_dir, flip)
        results["models"][name] = row
        (out / "summary.json").write_text(json.dumps(results, indent=2, default=float))
    return results


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.2f}"


def format_table(results: dict) -> str:
    """The comparison as a Markdown table, one row per model."""
    models = results["models"]
    bench_names = sorted({b for m in models.values() for b in m.get("benchmarks", {})})
    header = ["model", *bench_names]
    has_e2e = any("lfw_end_to_end" in m for m in models.values())
    has_low = any("lowres_accuracy" in m for m in models.values())
    has_course = any("course_set" in m for m in models.values())
    if has_e2e:
        header += ["LFW e2e", "TAR@1e-3"]
    if has_low:
        header += ["112px", "56px", "40px", "28px"]
    if has_course:
        header += ["course AUC"]
    header += ["MB", "ms/face"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, m in models.items():
        cells = [name]
        cells += [_pct(m.get("benchmarks", {}).get(b, {}).get("accuracy")) for b in bench_names]
        if has_e2e:
            e2e = m.get("lfw_end_to_end", {})
            cells += [
                _pct(e2e.get("accuracy")),
                _pct(e2e.get("tar_at_far_all_pairs", {}).get("0.001")),
            ]
        if has_low:
            low = m.get("lowres_accuracy", {})
            cells += [_pct(low.get(k)) for k in ("112", "56", "40", "28")]
        if has_course:
            cells += [_pct(m.get("course_set", {}).get("auc"))]
        cells += [str(m.get("file_mb", "n/a")), f"{m['latency_1_thread']['median_ms']:.0f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
