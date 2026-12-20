"""Check that the exported ONNX liveness model answers like the legacy PyTorch model.

Run it in an environment that has torch, torchvision, onnxruntime, mediapipe and opencv, with the
new package on the path. The legacy model class is loaded straight from its file, so nothing of
the legacy package has to be importable:

    PYTHONPATH=src python scripts/parity/liveness_model_parity.py \
        --frames data/innovation/frames --checkpoint checkpoints/liveness_best.pth \
        --legacy-model liveness/fas_model.py --onnx models/liveness.onnx

Per crop it compares the legacy network (built with the legacy `build_model` and the checkpoint
as saved), the new `LivenessNet` and the ONNX file, and reports the largest differences, how
many decisions at the 0.1678 threshold agree, and the ONNX speed on one CPU thread.
Exit code 0 when the largest logit difference is within 1e-4 and every decision agrees.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

from faceguard.liveness import preprocess
from faceguard.models.export import TOLERANCE, crops_from_folder
from faceguard.models.liveness import load_checkpoint
from faceguard.stages.liveness import OnnxPredictor, softmax


def load_legacy(model_file: Path, checkpoint: Path) -> torch.nn.Module:
    spec = importlib.util.spec_from_file_location("legacy_fas_model", model_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = module.build_model({"arch": "MobileNetV3Large-FT", "num_classes": 2})
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return net.eval()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/liveness_best.pth"))
    parser.add_argument("--legacy-model", type=Path, default=Path("liveness/fas_model.py"))
    parser.add_argument("--onnx", type=Path, default=Path("models/liveness.onnx"))
    parser.add_argument("--threshold", type=float, default=0.1678)
    args = parser.parse_args()

    crops = crops_from_folder(args.frames, limit=10_000)
    print(f"{len(crops)} real face crops")
    legacy = load_legacy(args.legacy_model, args.checkpoint)
    new = load_checkpoint(args.checkpoint)
    onnx = OnnxPredictor(args.onnx, threads=1)

    legacy_vs_new = new_vs_onnx = legacy_vs_onnx = p_diff = 0.0
    agree = 0
    times = []
    p_live = []
    for crop in crops:
        batch = preprocess(crop)
        x = torch.from_numpy(batch)
        with torch.no_grad():
            a = legacy(x)[0].numpy().astype(np.float64)
            b = new(x)[0].numpy().astype(np.float64)
        start = time.perf_counter()
        c = np.asarray(onnx(batch), dtype=np.float64)
        times.append((time.perf_counter() - start) * 1000)
        legacy_vs_new = max(legacy_vs_new, float(np.abs(a - b).max()))
        new_vs_onnx = max(new_vs_onnx, float(np.abs(b - c).max()))
        legacy_vs_onnx = max(legacy_vs_onnx, float(np.abs(a - c).max()))
        pa, pc = softmax(a)[0], softmax(c)[0]
        p_diff = max(p_diff, abs(pa - pc))
        agree += (pa >= args.threshold) == (pc >= args.threshold)
        p_live.append(pc)

    print(f"legacy  vs new LivenessNet : max logit diff {legacy_vs_new:.2e}")
    print(f"new     vs ONNX            : max logit diff {new_vs_onnx:.2e}")
    print(f"legacy  vs ONNX            : max logit diff {legacy_vs_onnx:.2e}")
    print(f"legacy  vs ONNX p(live)    : max diff {p_diff:.2e}")
    print(f"decisions at {args.threshold}: {agree}/{len(crops)} agree")
    print(f"p(live) range {min(p_live):.3f} .. {max(p_live):.3f}")
    print(
        f"ONNX, 1 thread: median {np.median(times):.2f} ms, p95 {np.percentile(times, 95):.2f} ms"
    )
    ok = legacy_vs_onnx <= TOLERANCE and agree == len(crops)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
