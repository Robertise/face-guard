"""Run a face-embedding model on aligned crops, whatever made it.

All four recognizers (our R1 and R2, the pretrained P1 and P2) follow one contract:

* input: an aligned face, 112 x 112, RGB, uint8 (the model's own scaling happens inside this
  module: ``(x / 255 - 0.5) / 0.5``, the scaling every one of them was trained with);
* output: a 512-dimensional vector of length 1. Two faces are compared with the dot product,
  which for unit vectors is the cosine of the angle between them.

An embedder is any callable that maps a batch ``(N, 112, 112, 3)`` uint8 RGB to ``(N, D)``
float32 unit vectors. The ONNX one needs only ONNX Runtime, so it works on any laptop.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

INPUT_SIZE = 112

Embedder = Callable[[np.ndarray], np.ndarray]


def preprocess(images_rgb: np.ndarray) -> np.ndarray:
    """uint8 (N, 112, 112, 3) RGB -> float32 (N, 3, 112, 112) in [-1, 1]."""
    images_rgb = np.asarray(images_rgb)
    if images_rgb.ndim == 3:
        images_rgb = images_rgb[None]
    if images_rgb.ndim != 4 or images_rgb.shape[1:] != (INPUT_SIZE, INPUT_SIZE, 3):
        raise ValueError(
            f"expected (N, {INPUT_SIZE}, {INPUT_SIZE}, 3) RGB crops, got {images_rgb.shape}"
        )
    if images_rgb.dtype != np.uint8:
        raise ValueError(f"expected uint8 crops, got {images_rgb.dtype}")
    x = images_rgb.astype(np.float32) / 127.5 - 1.0  # same as (x / 255 - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class OnnxEmbedder:
    """An exported recognizer, run with ONNX Runtime on the CPU."""

    def __init__(self, model_path: str | Path, threads: int = 1, name: str | None = None) -> None:
        import onnxruntime as ort

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"recognition model not found: {path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        first = self._session.get_inputs()[0]
        self._input = first.name
        batch = first.shape[0]
        # Some published files were exported for exactly one image at a time.
        self._fixed_batch = batch if isinstance(batch, int) else None
        self.name = name or path.stem
        self.path = path

    def __call__(self, images_rgb: np.ndarray) -> np.ndarray:
        x = preprocess(images_rgb)
        if self._fixed_batch is None:
            out = self._session.run(None, {self._input: x})[0]
        else:
            step = self._fixed_batch
            out = np.concatenate(
                [
                    self._session.run(None, {self._input: x[i : i + step]})[0]
                    for i in range(0, len(x), step)
                ]
            )
        return l2_normalize(out)


def embed_images(
    embedder: Embedder,
    images: np.ndarray | list[np.ndarray],
    batch_size: int = 128,
    flip: bool = True,
) -> np.ndarray:
    """Embeddings for many crops.

    With ``flip`` the mirrored crop is embedded too and the two vectors are added before
    normalising, the standard trick that makes a score a little steadier.
    """
    n = len(images)
    parts = []
    for start in range(0, n, batch_size):
        batch = np.stack(images[start : start + batch_size])
        emb = embedder(batch)
        if flip:
            emb = emb + embedder(np.ascontiguousarray(batch[:, :, ::-1]))
        parts.append(l2_normalize(emb))
    return np.concatenate(parts) if parts else np.zeros((0, 0), dtype=np.float32)
