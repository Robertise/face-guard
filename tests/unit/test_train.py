"""Training data, augmentation and the training loop, on a tiny made-up face set."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

from faceguard.eval.benchmarks import Benchmark  # noqa: E402
from faceguard.train import data as td  # noqa: E402
from faceguard.train.augment import AugmentConfig, augment, to_float  # noqa: E402
from faceguard.train.loop import TrainConfig, lr_at, train  # noqa: E402

IDENTITIES, PER_ID = 6, 16


def _face(identity: int, rng: np.random.Generator) -> np.ndarray:
    """A 112 x 112 RGB 'face': a colour and a pattern that belong to the identity, plus noise."""
    yy, xx = np.mgrid[0:112, 0:112] / 112.0
    base = np.array([(identity * 40) % 255, (identity * 90 + 60) % 255, (identity * 150) % 255])
    pattern = 60 * np.sin((identity + 1) * 6 * xx) * np.cos((identity + 2) * 5 * yy)
    image = base[None, None, :] + pattern[:, :, None] + rng.normal(0, 8, (112, 112, 3))
    return np.clip(image, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("faces")
    rng = np.random.default_rng(0)
    for identity in range(IDENTITIES):
        d = root / f"id{identity:02d}"
        d.mkdir()
        for k in range(PER_ID):
            cv2.imwrite(str(d / f"{k}.png"), cv2.cvtColor(_face(identity, rng), cv2.COLOR_RGB2BGR))
    (root / "empty_identity").mkdir()
    (root / "empty_identity" / "notes.txt").write_text("not a photo")
    return root


@pytest.fixture(scope="module")
def arrays_dir(folder, tmp_path_factory):
    out = tmp_path_factory.mktemp("arrays")
    td.build_array(folder, out, workers=2)
    return out


# ── data ─────────────────────────────────────────────────────────────────────────────────


def test_scan_numbers_identities_in_sorted_order_and_skips_empty_ones(folder) -> None:
    scan = td.scan_image_folder(folder)
    assert scan.classes == [f"id{i:02d}" for i in range(IDENTITIES)]
    assert len(scan.paths) == IDENTITIES * PER_ID
    assert scan.labels.tolist()[:PER_ID] == [0] * PER_ID


def test_scan_can_exclude_identities(folder) -> None:
    scan = td.scan_image_folder(folder, exclude=["id01", "id04"])
    assert scan.classes == ["id00", "id02", "id03", "id05"]
    assert scan.labels.max() == 3  # labels stay consecutive


def test_scan_errors(tmp_path) -> None:
    with pytest.raises(td.DataError, match="not found"):
        td.scan_image_folder(tmp_path / "missing")
    with pytest.raises(td.DataError, match="no photos"):
        td.scan_image_folder(tmp_path)


def test_decoded_array_round_trips_exactly(folder, arrays_dir) -> None:
    arrays = td.FaceArrays(arrays_dir)
    assert arrays.images.shape == (IDENTITIES * PER_ID, 112, 112, 3)
    assert arrays.num_classes == IDENTITIES
    scan = td.scan_image_folder(folder)
    for index in (0, 17, 95):
        want = cv2.cvtColor(cv2.imread(str(scan.paths[index])), cv2.COLOR_BGR2RGB)
        assert np.array_equal(arrays.images[index], want)
        assert arrays.labels[index] == scan.labels[index]
    manifest = json.loads((arrays_dir / "manifest.json").read_text())
    assert manifest["images"] == 96 and manifest["identities"] == 6


def test_build_array_resizes_other_sizes(tmp_path) -> None:
    d = tmp_path / "src" / "a"
    d.mkdir(parents=True)
    cv2.imwrite(str(d / "x.png"), np.full((64, 64, 3), 200, np.uint8))
    td.build_array(tmp_path / "src", tmp_path / "out", workers=1)
    assert td.FaceArrays(tmp_path / "out").images.shape == (1, 112, 112, 3)


def test_missing_arrays_give_a_helpful_error(tmp_path) -> None:
    with pytest.raises(td.DataError, match="train prepare"):
        td.FaceArrays(tmp_path)


def test_batches_depend_only_on_seed_and_epoch(arrays_dir) -> None:
    arrays = td.FaceArrays(arrays_dir)

    def labels(seed, epoch):
        return [b[1].tolist() for b in td.BatchLoader(arrays, 16, seed, epoch)]

    assert labels(0, 3) == labels(0, 3)
    assert labels(0, 3) != labels(0, 4)
    assert labels(0, 3) != labels(1, 3)
    loader = td.BatchLoader(arrays, 20, 0, 0)
    assert len(loader) == 96 // 20  # the incomplete last batch is dropped
    seen = np.concatenate([b[1].numpy() for b in loader])
    assert len(seen) == 80


def test_every_image_appears_once_per_epoch(arrays_dir) -> None:
    arrays = td.FaceArrays(arrays_dir)
    counts = np.zeros(IDENTITIES, dtype=int)
    for _, labels in td.BatchLoader(arrays, 16, 0, 0):
        for label in labels.tolist():
            counts[label] += 1
    assert counts.sum() == 96  # 96 divides by 16, so nothing is dropped


# ── augmentation ─────────────────────────────────────────────────────────────────────────


def test_augment_keeps_shape_and_range() -> None:
    images = torch.from_numpy(
        np.random.default_rng(0).integers(0, 256, (12, 112, 112, 3), dtype=np.uint8)
    )
    out = augment(
        images,
        AugmentConfig(lowres_p=1.0, blur_p=1.0, gray_p=1.0),
        torch.Generator().manual_seed(1),
    )
    assert out.shape == (12, 3, 112, 112)
    assert out.min() >= -1.0 and out.max() <= 1.0
    assert torch.isfinite(out).all()


def test_augment_off_returns_the_input() -> None:
    off = AugmentConfig(
        flip_p=0,
        max_shift=0,
        zoom=0,
        max_rotation_deg=0,
        brightness=0,
        contrast=0,
        lowres_p=0,
        blur_p=0,
        gray_p=0,
    )
    images = torch.from_numpy(
        np.random.default_rng(1).integers(0, 256, (4, 112, 112, 3), dtype=np.uint8)
    )
    out = augment(images, off, torch.Generator().manual_seed(0))
    assert torch.allclose(out, to_float(images), atol=2e-2)  # resampling at scale 1 is exact


def test_augment_flip_mirrors_the_image() -> None:
    cfg = AugmentConfig(
        flip_p=1.0,
        max_shift=0,
        zoom=0,
        max_rotation_deg=0,
        brightness=0,
        contrast=0,
        lowres_p=0,
        blur_p=0,
        gray_p=0,
    )
    images = torch.from_numpy(
        np.random.default_rng(2).integers(0, 256, (3, 112, 112, 3), dtype=np.uint8)
    )
    out = augment(images, cfg, torch.Generator().manual_seed(0))
    assert torch.allclose(out, to_float(images).flip(3), atol=2e-2)


def test_augment_is_reproducible_with_the_same_generator() -> None:
    images = torch.from_numpy(
        np.random.default_rng(3).integers(0, 256, (8, 112, 112, 3), dtype=np.uint8)
    )
    a = augment(images, AugmentConfig(), torch.Generator().manual_seed(5))
    b = augment(images, AugmentConfig(), torch.Generator().manual_seed(5))
    c = augment(images, AugmentConfig(), torch.Generator().manual_seed(6))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_lowres_damage_removes_detail() -> None:
    images = torch.from_numpy(
        np.random.default_rng(4).integers(0, 256, (8, 112, 112, 3), dtype=np.uint8)
    )
    plain = AugmentConfig(
        flip_p=0,
        max_shift=0,
        zoom=0,
        max_rotation_deg=0,
        brightness=0,
        contrast=0,
        lowres_p=0,
        blur_p=0,
        gray_p=0,
    )
    damaged = AugmentConfig(
        **{
            **{f: getattr(plain, f) for f in plain.__slots__},
            "lowres_p": 1.0,
            "lowres_range": (28, 28),
        }
    )
    sharp = augment(images, plain, torch.Generator().manual_seed(0))
    soft = augment(images, damaged, torch.Generator().manual_seed(0))
    assert soft.std() < 0.7 * sharp.std()  # noise images lose most of their contrast


# ── schedule and loop ────────────────────────────────────────────────────────────────────


def test_learning_rate_schedule() -> None:
    base, total, warm = 0.1, 100, 10
    assert lr_at(0, total, warm, base) == pytest.approx(0.01)
    assert lr_at(9, total, warm, base) == pytest.approx(base)
    assert lr_at(10, total, warm, base) == pytest.approx(base)
    assert lr_at(55, total, warm, base) == pytest.approx(base / 2, rel=0.01)
    assert lr_at(100, total, warm, base) == pytest.approx(0.0, abs=1e-9)


def _bench(seed: int = 9) -> Benchmark:
    rng = np.random.default_rng(seed)
    images, same = [], []
    for k in range(20):
        a = k % IDENTITIES
        match = k % 2 == 0
        b = a if match else (a + 1) % IDENTITIES
        images += [_face(a, rng), _face(b, rng)]
        same.append(match)
    return Benchmark("toy", np.stack(images), np.array(same))


def _cfg(arrays_dir, out, **kw) -> TrainConfig:
    base = dict(
        data_dir=str(arrays_dir),
        out_dir=str(out),
        bench_dir=None,
        backbone="mobilefacenet",
        head="arcface",
        epochs=2,
        batch_size=16,
        lr=0.1,
        margin=0.3,
        scale=16.0,
        warmup_epochs=0.5,
        log_every=1000,
        amp="off",
    )
    base.update(kw)
    return TrainConfig(**base)


def test_training_runs_logs_and_saves_checkpoints(arrays_dir, tmp_path) -> None:
    out = tmp_path / "run"
    summary = train(_cfg(arrays_dir, out), progress=lambda m: None, benchmarks=[_bench()])
    assert summary["images"] == 96 and summary["identities"] == 6
    assert (out / "last.pt").is_file() and (out / "best.pt").is_file()
    rows = (out / "train_log.csv").read_text().splitlines()
    assert len(rows) == 1 + 2
    losses = [float(r.split(",")[2]) for r in rows[1:]]
    assert losses[1] < losses[0]
    state = torch.load(out / "best.pt", weights_only=False)
    assert state["backbone"] == "mobilefacenet" and "toy" in state["scores"]


def test_stopping_and_resuming_gives_the_same_model(arrays_dir, tmp_path) -> None:
    straight = tmp_path / "straight"
    train(_cfg(arrays_dir, straight), progress=lambda m: None, benchmarks=[])
    split = tmp_path / "split"
    train(
        _cfg(arrays_dir, split, max_steps=6), progress=lambda m: None, benchmarks=[]
    )  # epoch 0 only
    assert torch.load(split / "last.pt", weights_only=False)["epoch"] == 0
    train(_cfg(arrays_dir, split), progress=lambda m: None, benchmarks=[])  # resumes at epoch 1
    a = torch.load(straight / "last.pt", weights_only=False)["model"]
    b = torch.load(split / "last.pt", weights_only=False)["model"]
    assert a.keys() == b.keys()
    for key in a:
        assert torch.allclose(a[key].float(), b[key].float(), atol=1e-5), key


def test_a_finished_run_is_not_trained_again(arrays_dir, tmp_path) -> None:
    out = tmp_path / "done"
    train(_cfg(arrays_dir, out), progress=lambda m: None, benchmarks=[])
    before = (out / "last.pt").read_bytes()
    summary = train(_cfg(arrays_dir, out), progress=lambda m: None, benchmarks=[])
    assert summary["epochs_run"] == 0
    assert (out / "last.pt").read_bytes() == before


def test_batch_larger_than_data_is_refused(arrays_dir, tmp_path) -> None:
    with pytest.raises(ValueError, match="batch size"):
        train(
            _cfg(arrays_dir, tmp_path / "x", batch_size=500), progress=lambda m: None, benchmarks=[]
        )


def test_find_identity_root_looks_through_wrapper_folders(tmp_path) -> None:
    deep = tmp_path / "archive" / "casia"
    for person in ("a", "b", "c"):
        (deep / person).mkdir(parents=True)
        for k in range(2):
            (deep / person / f"{k}.jpg").write_bytes(b"x")
    (tmp_path / "archive" / "readme").mkdir()
    (tmp_path / "archive" / "readme" / "notes.txt").write_text("hi")
    (tmp_path / "archive" / "other" / "x").mkdir(parents=True)
    (tmp_path / "archive" / "other" / "x" / "1.png").write_bytes(b"x")
    root, people, photos = td.find_identity_root(tmp_path)
    assert root == deep and people == 3 and photos == 6


def test_find_identity_root_errors(tmp_path) -> None:
    with pytest.raises(td.DataError, match="not found"):
        td.find_identity_root(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(td.DataError, match="no folder of photos"):
        td.find_identity_root(tmp_path / "empty")
