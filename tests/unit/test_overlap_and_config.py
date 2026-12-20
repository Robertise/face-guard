"""Overlap audit and training-config loading."""

from __future__ import annotations

import numpy as np
import pytest

from faceguard.recognition import overlap as ov


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_suspects_are_the_identities_whose_faces_show_up_in_a_benchmark() -> None:
    rng = np.random.default_rng(0)
    centroids = _unit(rng.normal(size=(30, 32)))
    names = [f"c{i:02d}" for i in range(30)]
    leaked = [3, 11, 25]
    lfw = np.concatenate([centroids[i] + rng.normal(scale=0.05, size=(4, 32)) for i in leaked])
    strangers = rng.normal(size=(200, 32))
    probes = {
        "lfw": _unit(np.concatenate([lfw, strangers])),
        "cfp": _unit(rng.normal(size=(50, 32))),
    }
    suspects = ov.find_suspects(names, centroids, probes, threshold=0.6, min_hits=2)
    assert sorted(s.identity for s in suspects) == ["c03", "c11", "c25"]
    assert all(s.hits >= 4 and s.best_score > 0.9 and s.best_source == "lfw" for s in suspects)


def test_a_single_chance_match_is_not_enough() -> None:
    rng = np.random.default_rng(1)
    centroids = _unit(rng.normal(size=(5, 16)))
    probe = _unit(centroids[2:3] + rng.normal(scale=0.01, size=(1, 16)))
    assert (
        ov.find_suspects(["a", "b", "c", "d", "e"], centroids, {"x": probe}, 0.5, min_hits=2) == []
    )
    one = ov.find_suspects(["a", "b", "c", "d", "e"], centroids, {"x": probe}, 0.5, min_hits=1)
    assert [s.identity for s in one] == ["c"]


def test_hits_add_up_across_benchmarks_and_blocks() -> None:
    centroid = np.array([[1.0, 0.0]])
    probe = np.array([[1.0, 0.0]] * 3)
    suspects = ov.find_suspects(["x"], centroid, {"a": probe, "b": probe}, 0.9, 1, block=2)
    assert suspects[0].hits == 6


def test_names_and_centroids_must_match() -> None:
    with pytest.raises(ValueError, match="one name per centroid"):
        ov.find_suspects(["a"], np.ones((2, 3)), {}, 0.5)


def test_centroids_average_a_few_photos_per_identity(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    folders = {}
    for name, colour in (("a", 200), ("b", 30)):
        d = tmp_path / name
        d.mkdir()
        files = []
        for k in range(8):
            cv2.imwrite(str(d / f"{k}.png"), np.full((112, 112, 3), colour, np.uint8))
            files.append(d / f"{k}.png")
        folders[name] = files
    (tmp_path / "empty").mkdir()
    seen = []

    def embed(batch):
        seen.append(len(batch))
        m = batch.reshape(len(batch), -1, 3).mean(axis=1)
        return np.concatenate([m, np.ones((len(m), 1))], axis=1).astype(np.float32)

    names, cents = ov.class_centroids(embed, {**folders, "empty": []}, per_class=3)
    assert names == ["a", "b"] and cents.shape == (2, 4)
    assert np.linalg.norm(cents, axis=1) == pytest.approx(1.0, abs=1e-5)
    assert sum(seen) == 6  # three photos per identity, not eight


# ── training config ──────────────────────────────────────────────────────────────────────


def test_train_config_loads_and_applies_overrides(tmp_path) -> None:
    pytest.importorskip("torch")
    from faceguard.train.config import TrainConfigError, load_train_config

    path = tmp_path / "t.yaml"
    path.write_text(
        "backbone: ir50\nhead: arcface\nepochs: 5\nmargin: 0.5\n"
        "augment:\n  lowres_range: [30, 60]\n"
    )
    cfg = load_train_config(path, epochs=2, out_dir=None)
    assert cfg.backbone == "ir50" and cfg.epochs == 2 and cfg.margin == 0.5
    assert cfg.augment.lowres_range == (30, 60)
    assert cfg.batch_size == 256  # default kept

    path.write_text("epoch: 5\n")
    with pytest.raises(TrainConfigError, match="unknown setting"):
        load_train_config(path)
    path.write_text("augment:\n  blurry: 1\n")
    with pytest.raises(TrainConfigError, match="unknown augment"):
        load_train_config(path)
    path.write_text("- 1\n")
    with pytest.raises(TrainConfigError, match="mapping"):
        load_train_config(path)
