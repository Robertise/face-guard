"""Convert the pretrained AdaFace IR-101 (P2) to an ONNX file FaceGuard can run.

P2 is published on Hugging Face as PyTorch code plus weights. FaceGuard runs every recognizer as an
ONNX file on the CPU, so this script loads P2 once and writes ``p2_adaface_ir101.onnx`` into the
models folder, together with a small JSON file that records exactly what was converted.

SECURITY: the model repository contains Python code (``wrapper.py``) that runs on your machine when
the model is loaded. Open the repository, read that file, pick a commit you have looked at and pass
it as ``--revision``. The script refuses to run without one, so the code you ran is the code you
read.

LICENCE: the weights were trained on WebFace4M; their licence terms follow that dataset and exclude
commercial use. The converted file is for comparison only and must not be redistributed.

Needs: torch, transformers, huggingface_hub, onnx, onnxruntime, and (for gated files) a login with
``huggingface-cli login``. This script was written without access to Hugging Face and has not been
run yet: the first run is also its test, and it checks its own output before it keeps the file.

    python scripts/train/convert_p2.py --revision <commit hash>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = "minchul/cvlface_adaface_ir101_webface4m"
TOLERANCE = 1e-4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--revision", required=True, help="commit hash of the model repository")
    parser.add_argument("--models-dir", default="models", help="where to write the ONNX file")
    args = parser.parse_args()

    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(REPO, trust_remote_code=True, revision=args.revision).eval()

    class Embedding(torch.nn.Module):
        """The model's embedding, normalised to length 1 (the contract of every recognizer)."""

        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.inner(x)
            if isinstance(out, (tuple, list)):
                out = out[0]
            return torch.nn.functional.normalize(out, dim=1)

    wrapped = Embedding(model).eval()
    out_dir = Path(args.models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "p2_adaface_ir101.onnx"
    dummy = torch.zeros(1, 3, 112, 112)
    kwargs = {
        "input_names": ["input"],
        "output_names": ["embedding"],
        "dynamic_axes": {"input": {0: "batch"}, "embedding": {0: "batch"}},
        "opset_version": 17,
    }
    if "dynamo" in torch.onnx.export.__code__.co_varnames:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(wrapped, dummy, str(onnx_path), **kwargs)

    # Keep the file only if ONNX Runtime reproduces PyTorch on random inputs.
    rng = np.random.default_rng(0)
    batch = rng.uniform(-1, 1, size=(8, 3, 112, 112)).astype(np.float32)
    with torch.no_grad():
        reference = wrapped(torch.from_numpy(batch)).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = session.run(None, {session.get_inputs()[0].name: batch})[0]
    worst = float(np.abs(reference - got).max())
    if worst > TOLERANCE:
        onnx_path.unlink()
        print(f"FAILED: ONNX differs from PyTorch by {worst:.2e}; file removed")
        return 1

    meta = {
        "source": REPO,
        "revision": args.revision,
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "max_embedding_diff": worst,
        "licence": "follows WebFace4M: research use only, do not redistribute",
        "input": "RGB 112x112, (x/255 - 0.5)/0.5",
    }
    onnx_path.with_suffix(".onnx.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {onnx_path} (max difference to PyTorch {worst:.2e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
