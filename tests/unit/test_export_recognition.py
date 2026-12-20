"""Export of a trained recognizer to ONNX, and running the result through the embedder."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from faceguard.models import export_recognition as exp  # noqa: E402
from faceguard.models.backbones import build_backbone  # noqa: E402
from faceguard.recognition.embedders import OnnxEmbedder, embed_images  # noqa: E402


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    model = build_backbone("mobilefacenet")
    model.train()
    for _ in range(3):  # give the batch-norm layers real statistics, as training would
        model(torch.randn(8, 3, 112, 112))
    path = tmp_path_factory.mktemp("ckpt") / "best.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "backbone": "mobilefacenet",
            "epoch": 4,
            "scores": {"lfw": {"accuracy": 0.9}},
        },
        path,
    )
    return path


@pytest.fixture(scope="module")
def exported(checkpoint, tmp_path_factory):
    out = tmp_path_factory.mktemp("onnx") / "r1.onnx"
    report = exp.export_recognition(checkpoint, out)
    return out, report


def test_export_matches_pytorch(exported) -> None:
    out, report = exported
    assert report.max_embedding_diff < exp.TOLERANCE
    assert report.min_cosine > 0.99999
    assert report.backbone == "mobilefacenet" and 0.9e6 < report.parameters < 1.5e6
    meta = json.loads(out.with_suffix(".onnx.json").read_text())
    assert meta["epoch"] == 4 and meta["benchmark_scores"]["lfw"]["accuracy"] == 0.9
    assert len(meta["checkpoint_sha256"]) == 64


def test_onnx_embedder_gives_unit_vectors_and_agrees_with_torch(exported, checkpoint) -> None:
    out, _ = exported
    embedder = OnnxEmbedder(out)
    rng = np.random.default_rng(0)
    crops = rng.integers(0, 256, size=(5, 112, 112, 3), dtype=np.uint8)
    got = embedder(crops)
    assert got.shape == (5, 512)
    assert np.linalg.norm(got, axis=1) == pytest.approx(1.0, abs=1e-5)
    model, _ = exp.load_backbone(checkpoint)
    x = torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    with torch.no_grad():
        ref = torch.nn.functional.normalize(model(x), dim=1).numpy()
    assert np.abs(got - ref).max() < 1e-4
    flipped = embed_images(embedder, list(crops), flip=True)
    assert flipped.shape == (5, 512)


def test_an_image_gets_the_same_embedding_alone_or_in_a_batch(exported) -> None:
    out, _ = exported
    embedder = OnnxEmbedder(out)
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 256, size=(2, 112, 112, 3), dtype=np.uint8)
    ea, eb = embedder(np.stack([a, b]))
    assert not np.array_equal(ea, eb)  # the model reads its input (an untrained one may still
    # map two noise images close together, so only exact equality is ruled out)
    assert float(ea @ embedder(a[None])[0]) > 0.9999
    assert float(eb @ embedder(b[None])[0]) > 0.9999


def test_a_missing_model_is_reported(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        OnnxEmbedder(tmp_path / "nope.onnx")


def test_a_bad_checkpoint_is_refused(tmp_path) -> None:
    path = tmp_path / "x.pt"
    torch.save({"weights": 1}, path)
    with pytest.raises(ValueError, match="not a recognition training checkpoint"):
        exp.load_backbone(path)


def test_a_failed_check_deletes_the_file(checkpoint, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(exp, "verify", lambda *a, **k: (1.0, 0.5))
    out = tmp_path / "bad.onnx"
    with pytest.raises(RuntimeError, match="file was removed"):
        exp.export_recognition(checkpoint, out)
    assert not out.exists()
