"""Export the liveness network to ONNX and check that the export did not change its answers.

ONNX is a framework-neutral file format. ONNX Runtime runs it on the CPU without PyTorch, which is
how the deployed pipeline works; PyTorch is only needed once, here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from faceguard.liveness import INPUT_SIZE, preprocess
from faceguard.models.liveness import LivenessNet, load_checkpoint

OPSET = 17
TOLERANCE = 1e-4  # largest accepted difference between PyTorch and ONNX logits


@dataclass(frozen=True, slots=True)
class ExportReport:
    onnx_path: Path
    inputs_checked: int
    max_logit_diff: float
    max_p_live_diff: float
    decisions_agree: bool


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_onnx(net: LivenessNet, out_path: Path) -> None:
    """Write ``net`` as an ONNX file with a free batch size and a fixed 80 x 80 input."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    kwargs: dict = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}},
        "opset_version": OPSET,
    }
    # Newer PyTorch defaults to a different exporter that needs extra packages; the classic one
    # is enough for this network. Older PyTorch has only the classic one and no such argument.
    if "dynamo" in torch.onnx.export.__code__.co_varnames:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(net, dummy, str(out_path), **kwargs)


def synthetic_crops(count: int, seed: int = 0) -> list[np.ndarray]:
    """Random BGR crops of varied size and texture, standing in for faces when none are given."""
    rng = np.random.default_rng(seed)
    crops = []
    for _ in range(count):
        h, w = rng.integers(60, 260, size=2)
        base = rng.integers(0, 256, size=(int(h), int(w), 3), dtype=np.uint8)
        gradient = np.linspace(0, 255, int(w), dtype=np.float32)[None, :, None]
        mixed = (0.5 * base + 0.5 * gradient * rng.random(3)).clip(0, 255)
        crops.append(mixed.astype(np.uint8))
    return crops


def crops_from_folder(folder: Path, limit: int = 400) -> list[np.ndarray]:
    """Cut liveness crops out of the photos in ``folder`` (searched recursively).

    Uses the same front-end and crop as the pipeline, so the export is checked on the pixels the
    model really sees. Photos without a detectable face are skipped.
    """
    import cv2

    from faceguard.core import Context, Frame
    from faceguard.liveness import crop_face
    from faceguard.stages.frontend import FaceFrontEnd

    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise FileNotFoundError(f"no .jpg or .png photos under {folder}")
    step = max(1, len(paths) // limit)
    front = FaceFrontEnd(align=False)
    crops: list[np.ndarray] = []
    try:
        for path in paths[::step]:
            image = cv2.imread(str(path))
            if image is None:
                continue
            out = front.run(Context(frame=Frame(image=image)))
            if out.result is None:
                continue
            crop = crop_face(image, out.result.box.as_xywh())
            if crop is not None:
                crops.append(crop)
    finally:
        front.close()
    return crops


def verify(
    net: LivenessNet,
    onnx_path: Path,
    crops: list[np.ndarray],
    threshold: float,
    threads: int = 1,
) -> ExportReport:
    """Run every crop through PyTorch and through ONNX Runtime and compare the outputs."""
    from faceguard.stages.liveness import OnnxPredictor, softmax

    predictor = OnnxPredictor(onnx_path, threads=threads)
    logit_diff = p_diff = 0.0
    agree = True
    for crop in crops:
        batch = preprocess(crop)
        with torch.no_grad():
            ref = net(torch.from_numpy(batch))[0].numpy().astype(np.float64)
        got = np.asarray(predictor(batch), dtype=np.float64)
        logit_diff = max(logit_diff, float(np.abs(ref - got).max()))
        p_ref, p_got = softmax(ref)[0], softmax(got)[0]
        p_diff = max(p_diff, float(abs(p_ref - p_got)))
        agree &= (p_ref >= threshold) == (p_got >= threshold)
    return ExportReport(onnx_path, len(crops), logit_diff, p_diff, agree)


def export_liveness(
    checkpoint: Path,
    out_path: Path,
    crops: list[np.ndarray] | None = None,
    threshold: float = 0.1678,
) -> ExportReport:
    """Load a checkpoint, export it, verify it, and write a small provenance file next to it.

    Raises ``RuntimeError`` when the ONNX outputs differ from PyTorch by more than ``TOLERANCE``;
    the file is deleted in that case so a bad export can never be used by accident.
    """
    net = load_checkpoint(checkpoint)
    export_onnx(net, out_path)
    report = verify(net, out_path, crops if crops else synthetic_crops(200), threshold)
    if report.max_logit_diff > TOLERANCE or not report.decisions_agree:
        out_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ONNX export differs from PyTorch (max logit difference {report.max_logit_diff:.2e}, "
            f"tolerance {TOLERANCE:.0e}); the file was removed"
        )
    provenance = {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": _sha256(checkpoint),
        "onnx_sha256": _sha256(out_path),
        "torch": torch.__version__,
        "opset": OPSET,
        "inputs_checked": report.inputs_checked,
        "max_logit_diff": report.max_logit_diff,
        "max_p_live_diff": report.max_p_live_diff,
    }
    out_path.with_suffix(".onnx.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return report
