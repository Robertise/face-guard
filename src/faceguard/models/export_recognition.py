"""Export a trained recognition model to ONNX and check the export did not change its answers.

The ONNX file takes ``(N, 3, 112, 112)`` floats in [-1, 1] and returns ``(N, 512)`` embeddings
that are already normalised to length 1, so a user of the file only needs a dot product.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from faceguard.models.backbones import INPUT_SIZE, build_backbone, count_parameters

OPSET = 17
TOLERANCE = 1e-4  # largest accepted difference between PyTorch and ONNX embeddings


@dataclass(frozen=True, slots=True)
class RecognitionExportReport:
    onnx_path: Path
    backbone: str
    parameters: int
    inputs_checked: int
    max_embedding_diff: float
    min_cosine: float


class Normalised(nn.Module):
    """A backbone followed by L2 normalisation."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.backbone(x), dim=1)


def load_backbone(checkpoint: str | Path) -> tuple[nn.Module, dict]:
    """The backbone of a training checkpoint, in eval mode, and the checkpoint's metadata."""
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "model" not in state or "backbone" not in state:
        raise ValueError(f"{checkpoint} is not a recognition training checkpoint")
    model = build_backbone(state["backbone"])
    cleaned = {k.removeprefix("module."): v for k, v in state["model"].items()}
    model.load_state_dict(cleaned, strict=True)
    meta = {k: state.get(k) for k in ("backbone", "epoch", "scores")}
    return model.eval(), meta


def export_onnx(model: nn.Module, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = Normalised(model).eval()
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    kwargs: dict = {
        "input_names": ["input"],
        "output_names": ["embedding"],
        "dynamic_axes": {"input": {0: "batch"}, "embedding": {0: "batch"}},
        "opset_version": OPSET,
    }
    if "dynamo" in torch.onnx.export.__code__.co_varnames:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(wrapped, dummy, str(out_path), **kwargs)


def random_inputs(count: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(count, 3, INPUT_SIZE, INPUT_SIZE)).astype(np.float32)


def verify(model: nn.Module, onnx_path: Path, inputs: np.ndarray) -> tuple[float, float]:
    """Largest embedding difference and smallest cosine between PyTorch and ONNX Runtime."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    wrapped = Normalised(model).eval()
    worst, min_cos = 0.0, 1.0
    for start in range(0, len(inputs), 16):
        batch = inputs[start : start + 16]
        with torch.no_grad():
            ref = wrapped(torch.from_numpy(batch)).numpy()
        got = session.run(None, {name: batch})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
        min_cos = min(min_cos, float(np.sum(ref * got, axis=1).min()))
    return worst, min_cos


def export_recognition(
    checkpoint: Path, out_path: Path, inputs: np.ndarray | None = None
) -> RecognitionExportReport:
    """Export, verify, write a provenance file; delete the file and raise if it differs."""
    model, meta = load_backbone(checkpoint)
    export_onnx(model, out_path)
    data = inputs if inputs is not None else random_inputs(48)
    worst, min_cos = verify(model, out_path, data)
    if worst > TOLERANCE:
        out_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ONNX export differs from PyTorch (max difference {worst:.2e}, tolerance "
            f"{TOLERANCE:.0e}); the file was removed"
        )
    provenance = {
        "checkpoint": Path(checkpoint).name,
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "backbone": meta["backbone"],
        "parameters": count_parameters(model),
        "epoch": meta["epoch"],
        "benchmark_scores": meta["scores"],
        "torch": torch.__version__,
        "opset": OPSET,
        "inputs_checked": len(data),
        "max_embedding_diff": worst,
        "min_cosine": min_cos,
    }
    out_path.with_suffix(".onnx.json").write_text(
        json.dumps(provenance, indent=2, default=float) + "\n"
    )
    return RecognitionExportReport(
        out_path, meta["backbone"], count_parameters(model), len(data), worst, min_cos
    )
