"""Emotion: FER+ loading, the network, training, export, the stage, and the command."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from typer.testing import CliRunner

from faceguard.core import Context, Frame
from faceguard.emotion import EMOTIONS, SIZE, preprocess, softmax
from faceguard.stages.emotion import EmotionStage, build_emotion
from faceguard.stages.frontend import FaceBox, FrontEndResult

FER_COLUMNS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear"]


def write_fer(tmp_path, n_per_split=56, seed=0, drop_last_label=False, wrong_usage=False):
    """Fake FER2013 + FER+ files. Class k's faces are a bright stripe at row k (learnable)."""
    rng = np.random.default_rng(seed)
    splits = (
        ["Training"] * n_per_split * 3
        + ["PublicTest"] * n_per_split
        + ["PrivateTest"] * n_per_split
    )
    rows, label_rows = [], []
    for i, usage in enumerate(splits):
        majority = i % 7  # index in FER+ column order
        image = rng.integers(0, 40, (SIZE, SIZE))
        image[majority * 6 : majority * 6 + 4, :] = 230
        rows.append(
            {"emotion": majority, "pixels": " ".join(map(str, image.ravel())), "Usage": usage}
        )
        votes = {c: 0 for c in FER_COLUMNS}
        votes[FER_COLUMNS[majority]] = 8
        votes[FER_COLUMNS[(majority + 1) % 7]] = 2
        label_rows.append({"Usage": usage, "Image name": f"fer{i:07d}.png", **votes,
                           "contempt": 0, "unknown": 0, "NF": 0})  # fmt: skip
    # one face nobody could label: leave it out
    label_rows[0].update({c: 0 for c in FER_COLUMNS}, unknown=10)
    if wrong_usage:
        label_rows[5]["Usage"] = "PrivateTest"
    if drop_last_label:
        label_rows.pop()
    fer = tmp_path / "fer2013.csv"
    labels = tmp_path / "fer2013new.csv"
    with fer.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["emotion", "pixels", "Usage"])
        writer.writeheader()
        writer.writerows(rows)
    with labels.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(label_rows[0]))
        writer.writeheader()
        writer.writerows(label_rows)
    return fer, labels


def test_classes_and_preprocess():
    assert EMOTIONS == ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
    face = np.full((112, 112, 3), 255, np.uint8)
    x = preprocess(face)
    assert x.shape == (1, 1, SIZE, SIZE) and x.dtype == np.float32
    assert x.max() == pytest.approx(1.0) and preprocess(np.zeros((9, 9, 3), np.uint8)).min() == -1.0
    assert preprocess(np.full((60, 40), 128, np.uint8)).shape == (1, 1, SIZE, SIZE)
    with pytest.raises(ValueError, match="empty"):
        preprocess(np.zeros((0, 0, 3), np.uint8))


def test_softmax_sums_to_one_and_is_stable():
    p = softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert p.sum() == pytest.approx(1.0) and p.argmax() == 1


torch = pytest.importorskip("torch")

from faceguard.models.emotion import EmotionNet  # noqa: E402
from faceguard.train.emotion import (  # noqa: E402
    EmotionDataError,
    EmotionTrainConfig,
    augment,
    evaluate,
    export_emotion_onnx,
    load_fer_plus,
    train_emotion,
)


def test_loader_splits_maps_votes_and_drops_unlabelled_faces(tmp_path):
    fer, labels = write_fer(tmp_path)
    splits = load_fer_plus(fer, labels)
    assert {k: len(v.labels) for k, v in splits.items()} == {"train": 167, "val": 56, "test": 56}
    train = splits["train"]
    assert train.images.shape == (167, SIZE, SIZE) and train.images.dtype == np.uint8
    assert np.allclose(train.soft.sum(axis=1), 1.0)
    # face index 1 is the first kept training face: FER+ column 1 = "happiness" -> our "happy"
    assert EMOTIONS[train.labels[0]] == "happy"
    assert train.soft[0, EMOTIONS.index("happy")] == pytest.approx(0.8)
    assert train.soft[0, EMOTIONS.index("surprise")] == pytest.approx(0.2)


def test_loader_rejects_mismatching_files(tmp_path):
    fer, labels = write_fer(tmp_path, drop_last_label=True)
    with pytest.raises(EmotionDataError, match="faces but"):
        load_fer_plus(fer, labels)
    fer, labels = write_fer(tmp_path, wrong_usage=True)
    with pytest.raises(EmotionDataError, match="disagree"):
        load_fer_plus(fer, labels)
    with pytest.raises(EmotionDataError, match="not found"):
        load_fer_plus(tmp_path / "nope.csv", labels)
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(EmotionDataError, match="columns"):
        load_fer_plus(bad, labels)
    with pytest.raises(EmotionDataError, match="columns"):
        load_fer_plus(fer, bad)


def test_network_shape_size_and_argument_check():
    net = EmotionNet()
    assert net(torch.zeros(3, 1, SIZE, SIZE)).shape == (3, 7)
    assert 0.5e6 < sum(p.numel() for p in net.parameters()) < 3e6
    with pytest.raises(ValueError):
        EmotionNet(width=2)


def test_augment_keeps_shape_range_and_changes_the_batch():
    x = torch.rand(16, 1, SIZE, SIZE) * 2 - 1
    out = augment(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and out.min() >= -1 and out.max() <= 1
    assert not torch.equal(out, x)


def test_training_learns_the_made_up_task_and_reports_honest_numbers(tmp_path):
    fer, labels = write_fer(tmp_path)
    splits = load_fer_plus(fer, labels)
    cfg = EmotionTrainConfig(epochs=20, batch_size=32, lr=3e-3, width=8, warmup_epochs=1)
    lines = []
    summary = train_emotion(splits, tmp_path / "out", cfg, device="cpu", log=lines.append)
    assert summary["val"]["accuracy"] > 0.6 and summary["test"]["accuracy"] > 0.6
    assert len(summary["history"]) == 20 and lines[-1].startswith("epoch 20/20")
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert saved["test"]["n"] == 56 and (tmp_path / "out" / "best.pt").is_file()
    assert np.array(saved["test"]["confusion"]).sum() == 56


def test_evaluate_computes_accuracy_f1_and_confusion():
    class Fixed(torch.nn.Module):
        """Predicts class 0 for every face."""

        def forward(self, x):
            out = torch.zeros(len(x), 7)
            out[:, 0] = 1.0
            return out

    from faceguard.train.emotion import FerSplit

    split = FerSplit(
        images=np.zeros((4, SIZE, SIZE), np.uint8),
        votes=np.zeros((4, 7), np.float32),
        soft=np.zeros((4, 7), np.float32),
        labels=np.array([0, 0, 1, 2]),
    )
    result = evaluate(Fixed(), split, "cpu")
    assert result["accuracy"] == 0.5
    assert (
        result["per_class_recall"]["angry"] == 1.0 and result["per_class_recall"]["disgust"] == 0.0
    )
    # precision of class 0 is 2/4, recall 1: F1 = 2/3; classes 1 and 2 score 0; mean over 3 present
    assert result["macro_f1"] == pytest.approx((2 / 3) / 3)


def test_export_matches_torch_and_the_stage_uses_it(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    fer, labels = write_fer(tmp_path)
    splits = load_fer_plus(fer, labels)
    cfg = EmotionTrainConfig(epochs=2, batch_size=32, width=8, warmup_epochs=1)
    train_emotion(splits, tmp_path / "out", cfg, device="cpu")
    export_emotion_onnx(tmp_path / "out" / "best.pt", tmp_path / "models" / "emotion.onnx")

    stage = EmotionStage(models_dir=tmp_path / "models")
    face = np.random.default_rng(0).integers(0, 255, (112, 112, 3)).astype(np.uint8)
    out = stage.run(make_ctx(face))
    result = out.result
    assert result.label in EMOTIONS and 0 < result.confidence <= 1
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    assert result.emoji
    net = EmotionNet(8)
    net.load_state_dict(torch.load(tmp_path / "out" / "best.pt", weights_only=True)["model"])
    net.eval()
    with torch.no_grad():
        expected = torch.softmax(net(torch.from_numpy(preprocess(face))), dim=1)[0].numpy()
    assert np.allclose([result.probabilities[e] for e in EMOTIONS], expected, atol=1e-4)


def make_ctx(bgr):
    front = FrontEndResult(box=FaceBox(0, 0, 10, 10, 0.9), faces_detected=1, aligned=bgr)
    return Context(frame=Frame(image=np.zeros((48, 64, 3), np.uint8)), results={"frontend": front})


def test_stage_with_a_fake_predictor_and_no_face():
    def predictor(x):
        assert x.shape == (1, 1, SIZE, SIZE)
        logits = np.zeros((1, 7), np.float32)
        logits[0, EMOTIONS.index("happy")] = 5.0
        return logits

    stage = EmotionStage(predictor=predictor)
    result = stage.run(make_ctx(np.zeros((112, 112, 3), np.uint8))).result
    assert result.label == "happy" and result.confidence > 0.9
    assert stage.run(make_ctx(None)).result is None
    assert isinstance(build_emotion("e", {"predictor": predictor}), EmotionStage)


def test_stage_without_a_model_file_explains_how_to_get_it(tmp_path):
    pytest.importorskip("onnxruntime")
    with pytest.raises(FileNotFoundError, match="train emotion"):
        EmotionStage(models_dir=tmp_path)


def test_train_emotion_command(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from faceguard.cli import app

    fer, labels = write_fer(tmp_path)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "train", "emotion", "--fer", str(fer), "--labels", str(labels),
            "--out", str(tmp_path / "ckpt"), "--epochs", "1", "--batch-size", "32",
            "--device", "cpu", "--models-dir", str(tmp_path / "models"),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert (tmp_path / "models" / "emotion.onnx").is_file()
    assert "test accuracy" in result.output
    bad = runner.invoke(
        app, ["train", "emotion", "--fer", str(tmp_path / "x.csv"), "--labels", str(labels)]
    )
    assert bad.exit_code == 2 and "not found" in bad.output
