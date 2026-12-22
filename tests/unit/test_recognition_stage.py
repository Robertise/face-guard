"""The recognition stage and the embedder it uses, with fake models and a real exported one."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from faceguard.core import REGISTRY, Context, Frame
from faceguard.recognition import embedders as emb
from faceguard.stages import recognition as rec


def _ctx(aligned):
    ctx = Context(frame=Frame(image=np.zeros((10, 10, 3), np.uint8)))
    ctx.results["frontend"] = SimpleNamespace(aligned=aligned)
    return ctx


def test_preprocess_scales_to_minus_one_one_and_orders_channels() -> None:
    x = np.zeros((2, 112, 112, 3), np.uint8)
    x[0, :, :, 0] = 255  # red channel only
    out = emb.preprocess(x)
    assert out.shape == (2, 3, 112, 112) and out.dtype == np.float32
    assert out[0, 0].min() == 1.0 and out[0, 1].max() == -1.0
    assert out[1].max() == -1.0


@pytest.mark.parametrize(
    "bad",
    [np.zeros((112, 112, 3), np.float32), np.zeros((2, 64, 64, 3), np.uint8), np.zeros((4, 4))],
)
def test_preprocess_rejects_bad_crops(bad) -> None:
    with pytest.raises(ValueError):
        emb.preprocess(bad)


def test_stage_passes_the_aligned_face_as_rgb_and_returns_a_unit_vector() -> None:
    seen = {}

    def fake(batch):
        seen["batch"] = batch
        return emb.l2_normalize(np.arange(1, 5, dtype=np.float32)[None])

    stage = rec.RecognitionStage(model="r1", embedder=fake)
    aligned = np.zeros((112, 112, 3), np.uint8)
    aligned[..., 0] = 10  # blue in BGR
    aligned[..., 2] = 200  # red in BGR
    out = stage.run(_ctx(aligned))
    assert out.stop is None
    assert out.result.model == "r1"
    assert np.linalg.norm(out.result.vector) == pytest.approx(1.0, abs=1e-6)
    rgb = seen["batch"][0]
    assert rgb[0, 0, 0] == 200 and rgb[0, 0, 2] == 10  # red first: BGR was flipped


def test_stage_stops_when_there_is_no_aligned_face() -> None:
    stage = rec.RecognitionStage(embedder=lambda b: b)
    out = stage.run(_ctx(None))
    assert out.stop == "no_landmarks" and out.result is None


def test_stage_needs_the_frontend_result() -> None:
    stage = rec.RecognitionStage(embedder=lambda b: b)
    ctx = Context(frame=Frame(image=np.zeros((4, 4, 3), np.uint8)))
    with pytest.raises(RuntimeError, match="frontend"):
        stage.run(ctx)


def test_unknown_model_and_missing_file_have_helpful_messages(tmp_path) -> None:
    with pytest.raises(ValueError, match="unknown recognition model"):
        rec.model_path("r9")
    with pytest.raises(FileNotFoundError, match="faceguard export recognition"):
        rec.RecognitionStage(model="r2", models_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="--with-pretrained"):
        rec.RecognitionStage(model="p1", models_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="convert_p2"):
        rec.RecognitionStage(model="p2", models_dir=tmp_path)


def test_stage_type_is_registered_and_buildable_from_config(tmp_path) -> None:
    assert "recognition" in REGISTRY
    with pytest.raises(FileNotFoundError):
        REGISTRY.build("recognition", "recognition", {"model": "r1", "models_dir": str(tmp_path)})


def test_embed_images_adds_the_mirrored_embedding() -> None:
    calls = []

    def fake(batch):
        calls.append(batch.copy())
        return np.tile(np.array([1.0, float(batch[0, 0, 0, 0])]), (len(batch), 1))

    images = [np.full((112, 112, 3), 7, np.uint8)] * 3
    out = emb.embed_images(fake, images, batch_size=2, flip=True)
    assert out.shape == (3, 2)
    assert len(calls) == 4  # two batches, each plain and mirrored
    assert np.linalg.norm(out, axis=1) == pytest.approx(1.0, abs=1e-6)
    assert len(emb.embed_images(fake, images, batch_size=2, flip=False)) == 3
    assert len(calls) == 6


def test_embed_images_mirror_is_horizontal() -> None:
    seen = []
    image = np.arange(112, dtype=np.uint8)[None, :, None].repeat(112, 0).repeat(3, 2)
    emb.embed_images(lambda b: seen.append(b.copy()) or np.ones((len(b), 2)), [image], flip=True)
    assert np.array_equal(seen[1][0], image[:, ::-1])


def test_presets_name_the_models() -> None:
    assert rec.resolve_model("fast") == "r1" and rec.resolve_model("accurate") == "r2"
    assert rec.resolve_model("p1") == "p1"
    stage = rec.RecognitionStage(model="accurate", embedder=lambda b: b)
    assert stage.model == "r2"
    assert rec.model_path("fast", "m").name == "r1.onnx"
    with pytest.raises(FileNotFoundError, match="r1.onnx"):
        rec.RecognitionStage(model="fast", models_dir="/nonexistent")
