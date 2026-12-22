"""The recognition commands end to end on a tiny made-up dataset:
prepare -> train -> export -> evaluate, all through the command line."""

from __future__ import annotations

import dataclasses
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from faceguard import assets  # noqa: E402
from faceguard.cli import app  # noqa: E402

runner = CliRunner()


def _face(identity: int, rng) -> np.ndarray:
    yy, xx = np.mgrid[0:112, 0:112] / 112.0
    base = np.array([(identity * 40) % 255, (identity * 90 + 60) % 255, (identity * 150) % 255])
    pattern = 60 * np.sin((identity + 1) * 6 * xx) * np.cos((identity + 2) * 5 * yy)
    out = base[None, None, :] + pattern[:, :, None] + rng.normal(0, 8, (112, 112, 3))
    return np.clip(out, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("ws")
    rng = np.random.default_rng(0)
    for identity in range(6):
        d = root / "photos" / f"id{identity}"
        d.mkdir(parents=True)
        for k in range(16):
            cv2.imwrite(str(d / f"{k}.png"), _face(identity, rng))
    bins = root / "bins"
    bins.mkdir()
    images, same = [], []
    for k in range(40):
        a, match = k % 6, k % 2 == 0
        b = a if match else (a + 1) % 6
        for person in (a, b):
            images.append(cv2.imencode(".png", _face(person, rng))[1].tobytes())
        same.append(match)
    (bins / "lfw.bin").write_bytes(pickle.dumps((images, same)))
    (root / "train.yaml").write_text(
        "backbone: mobilefacenet\nhead: arcface\nepochs: 2\nbatch_size: 16\nmargin: 0.3\n"
        "scale: 16.0\nwarmup_epochs: 0.5\namp: 'off'\nlog_every: 1000\n"
        f"data_dir: {(root / 'arrays').as_posix()}\nout_dir: {(root / 'run').as_posix()}\n"
        f"bench_dir: {bins.as_posix()}\n"
    )
    return root


def test_prepare_train_export_and_evaluate(workspace) -> None:
    prep = runner.invoke(
        app,
        [
            "train",
            "prepare",
            "--source",
            str(workspace / "photos"),
            "--out",
            str(workspace / "arrays"),
        ],
    )
    assert prep.exit_code == 0, prep.output
    assert "96 photos of 6 people" in prep.output

    run = runner.invoke(app, ["train", "run", str(workspace / "train.yaml")])
    assert run.exit_code == 0, run.output
    assert (workspace / "run" / "best.pt").is_file()
    assert '"images": 96' in run.output

    onnx = workspace / "models" / "r1.onnx"
    exp = runner.invoke(
        app,
        [
            "export",
            "recognition",
            "--checkpoint",
            str(workspace / "run" / "best.pt"),
            "--name",
            "r1",
            "--out",
            str(onnx),
        ],
    )
    assert exp.exit_code == 0, exp.output
    assert onnx.is_file() and "max embedding difference" in exp.output

    ev = runner.invoke(
        app,
        [
            "eval",
            "recognition",
            "--models",
            "r1,r2",
            "--models-dir",
            str(workspace / "models"),
            "--bins",
            str(workspace / "bins"),
            "--lfw",
            str(workspace / "none"),
            "--course",
            str(workspace / "none"),
            "--out",
            str(workspace / "eval"),
            "--no-flip",
        ],
    )
    assert ev.exit_code == 0, ev.output
    assert "skipping r2" in ev.output  # that file does not exist
    summary = json.loads((workspace / "eval" / "summary.json").read_text())
    assert list(summary["models"]) == ["r1"]
    assert summary["models"]["r1"]["benchmarks"]["lfw"]["pairs"] == 40
    assert (workspace / "eval" / "table.md").read_text().startswith("| model | lfw |")


def test_train_run_reports_a_bad_config(workspace, tmp_path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("epoch: 3\n")
    result = runner.invoke(app, ["train", "run", str(bad)])
    assert result.exit_code == 2 and "unknown setting" in result.output


def test_train_run_reports_missing_data(tmp_path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"data_dir: {(tmp_path / 'nothing').as_posix()}\n")
    result = runner.invoke(app, ["train", "run", str(cfg)])
    assert result.exit_code == 2 and "train prepare" in result.output
    assert not (Path("checkpoints") / "recognition" / "run").exists()  # nothing was created


def test_prepare_can_exclude_identities(workspace, tmp_path) -> None:
    exclude = tmp_path / "exclude.txt"
    exclude.write_text("id1\nid4\n")
    result = runner.invoke(
        app,
        [
            "train",
            "prepare",
            "--source",
            str(workspace / "photos"),
            "--out",
            str(tmp_path / "arr"),
            "--exclude",
            str(exclude),
        ],
    )
    assert result.exit_code == 0 and "64 photos of 4 people" in result.output
    missing = runner.invoke(
        app,
        [
            "train",
            "prepare",
            "--source",
            str(workspace / "photos"),
            "--out",
            str(tmp_path / "x"),
            "--exclude",
            str(tmp_path / "nope.txt"),
        ],
    )
    assert missing.exit_code == 2


def test_export_recognition_input_errors(tmp_path) -> None:
    wrong_name = runner.invoke(
        app, ["export", "recognition", "--checkpoint", "x.pt", "--name", "p1"]
    )
    assert wrong_name.exit_code == 2
    missing = runner.invoke(app, ["export", "recognition", "--checkpoint", str(tmp_path / "x.pt")])
    assert missing.exit_code == 1 and "checkpoint not found" in missing.output


def test_eval_recognition_without_any_model_explains_what_to_do(tmp_path) -> None:
    result = runner.invoke(
        app,
        [
            "eval",
            "recognition",
            "--models-dir",
            str(tmp_path),
            "--bins",
            str(tmp_path),
            "--lfw",
            str(tmp_path / "n"),
            "--course",
            str(tmp_path / "n"),
        ],
    )
    assert result.exit_code == 2 and "no model to score" in result.output


def test_setup_skips_the_pretrained_model_unless_asked(tmp_path, monkeypatch) -> None:
    import hashlib
    import io
    import zipfile

    payload = b"onnx" * 300
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("w.onnx", payload)
    archive = tmp_path / "bundle.zip"
    archive.write_bytes(buffer.getvalue())
    fake = dataclasses.replace(
        assets.OPTIONAL_ASSETS[0],
        url=archive.as_uri(),
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        member="w.onnx",
        archive_sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),
        archive_size=len(buffer.getvalue()),
    )
    monkeypatch.setattr(assets, "OPTIONAL_ASSETS", (fake,))
    monkeypatch.setattr(assets, "ASSETS", ())
    plain = runner.invoke(app, ["setup", "--dir", str(tmp_path / "m")])
    assert plain.exit_code == 0 and "--with-pretrained" in plain.output
    assert not (tmp_path / "m" / fake.name).exists()
    both = runner.invoke(app, ["setup", "--dir", str(tmp_path / "m"), "--with-pretrained"])
    assert both.exit_code == 0 and "downloaded" in both.output
    assert (tmp_path / "m" / fake.name).read_bytes() == payload


def test_inspect_reports_where_the_people_are(workspace) -> None:
    result = runner.invoke(app, ["train", "inspect", str(workspace)])
    assert result.exit_code == 0
    assert "6 people, 96 photos" in result.output and "train prepare --source" in result.output
    missing = runner.invoke(app, ["train", "inspect", str(workspace / "nope")])
    assert missing.exit_code == 2
