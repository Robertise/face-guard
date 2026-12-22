"""The lighting commands through the command line, on made-up crops."""

from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from faceguard.cli import app  # noqa: E402

runner = CliRunner()


def _crops(n: int = 10) -> np.ndarray:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:112, 0:112]
    base = 130 + 30 * np.sin(xx / 12.0) * np.cos(yy / 15.0)
    return np.stack(
        [np.clip(base[..., None] + rng.normal(0, 5, (112, 112, 3)), 0, 255) for _ in range(n)]
    ).astype(np.uint8)


def test_train_lighting_from_an_npz_writes_checkpoint_history_and_onnx(tmp_path):
    data = tmp_path / "crops.npz"
    np.savez(data, crops=_crops(), ok=np.ones(10, dtype=bool))
    result = runner.invoke(
        app,
        [
            "train", "lighting", "--data", str(data), "--out", str(tmp_path / "ckpt"),
            "--steps", "3", "--batch-size", "4", "--device", "cpu",
            "--models-dir", str(tmp_path / "models"),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert (tmp_path / "ckpt" / "last.pt").is_file()
    assert json.loads((tmp_path / "ckpt" / "history.json").read_text())
    assert (tmp_path / "models" / "lighting.onnx").is_file()
    assert "wrote" in result.output


def test_train_lighting_from_a_prepared_folder(tmp_path):
    folder = tmp_path / "decoded"
    folder.mkdir()
    np.save(folder / "images.npy", _crops(8))
    np.save(folder / "labels.npy", np.arange(8))
    (folder / "manifest.json").write_text(json.dumps({"images": 8}))
    result = runner.invoke(
        app,
        [
            "train", "lighting", "--data", str(folder), "--out", str(tmp_path / "c"),
            "--steps", "2", "--batch-size", "4", "--device", "cpu",
            "--models-dir", str(tmp_path / "m"),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert (tmp_path / "m" / "lighting.onnx").is_file()


def test_train_lighting_reports_a_missing_dataset(tmp_path):
    result = runner.invoke(app, ["train", "lighting", "--data", str(tmp_path / "nope")])
    assert result.exit_code == 2
    assert "error" in result.output.lower()


def test_eval_lighting_reports_a_missing_model(tmp_path):
    result = runner.invoke(
        app,
        [
            "eval",
            "lighting",
            "--model",
            "r1",
            "--models-dir",
            str(tmp_path),
            "--lfw",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 2
    assert "r1.onnx not found" in result.output
