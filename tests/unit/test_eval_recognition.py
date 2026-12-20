"""The recognition evaluation on tiny made-up photo sets and a colour-based fake model."""

from __future__ import annotations

import json
import pickle
import sys
import types

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from faceguard.eval import benchmarks as bm  # noqa: E402
from faceguard.eval import recognition as ev  # noqa: E402

PEOPLE, PHOTOS = 20, 3


def _photo(person: int, size: int, rng) -> np.ndarray:
    """A BGR photo whose colour tells who it is."""
    colour = np.array(
        [(person * 37) % 200 + 30, (person * 71) % 200 + 30, (person * 113) % 200 + 30]
    )
    return np.clip(colour + rng.normal(0, 6, (size, size, 3)), 0, 255).astype(np.uint8)


def fake_embedder(batch_rgb: np.ndarray) -> np.ndarray:
    """Embeds a crop as its mean colour (a stand-in for a model that recognises the person)."""
    mean = batch_rgb.reshape(len(batch_rgb), -1, 3).mean(axis=1)
    v = np.concatenate([mean, np.ones((len(mean), 1)) * 50], axis=1).astype(np.float32)
    v[:, :3] -= 100  # centre so that different colours point in different directions
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def random_embedder(batch_rgb: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(int(batch_rgb.sum()) % 2**32)
    v = rng.normal(size=(len(batch_rgb), 8)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def aligner(image_bgr: np.ndarray):
    if image_bgr[0, 0, 0] == 0 and image_bgr[0, 1, 0] == 0:  # the "no face" marker
        return None
    return cv2.cvtColor(cv2.resize(image_bgr, (112, 112)), cv2.COLOR_BGR2RGB)


@pytest.fixture(scope="module")
def lfw_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("lfw")
    rng = np.random.default_rng(0)
    for p in range(PEOPLE):
        folder = root / "lfw_funneled" / f"Person{p:02d}"
        folder.mkdir(parents=True)
        for k in range(1, PHOTOS + 1):
            cv2.imwrite(str(folder / f"Person{p:02d}_{k:04d}.jpg"), _photo(p, 64, rng), [1, 100])
    lines = ["10 6"]
    for fold in range(10):
        for j in range(6):
            p = (fold * 2 + j) % PEOPLE
            lines.append(f"Person{p:02d} 1 2")
        for j in range(6):
            p, q = (fold + j) % PEOPLE, (fold + j + 7) % PEOPLE
            lines.append(f"Person{p:02d} 3 Person{q:02d} 1")
    (root / "pairs.txt").write_text("\n".join(lines))
    return root


def test_load_lfw_reads_pairs_and_photos(lfw_root) -> None:
    lfw = ev.load_lfw(lfw_root)
    assert len(lfw.paths) == PEOPLE * PHOTOS
    assert len(lfw.pairs) == 120 and lfw.same.sum() == 60
    a, b = lfw.pairs[0]
    assert lfw.names[a] == lfw.names[b] and lfw.paths[a] != lfw.paths[b]  # a "same" pair
    a, b = lfw.pairs[6]
    assert lfw.names[a] != lfw.names[b] and not lfw.same[6]


def test_load_lfw_errors(tmp_path, lfw_root) -> None:
    with pytest.raises(ev.EvalError, match="expected lfw_funneled"):
        ev.load_lfw(tmp_path)
    bad = tmp_path / "bad"
    (bad / "lfw_funneled" / "A").mkdir(parents=True)
    (bad / "lfw_funneled" / "A" / "A_0001.jpg").write_bytes(b"x")
    (bad / "pairs.txt").write_text("10 1\nA 1 9\n")
    with pytest.raises(ev.EvalError, match="not in lfw_funneled"):
        ev.load_lfw(bad)


def test_crops_skip_missing_faces_and_use_the_cache(lfw_root, tmp_path) -> None:
    lfw = ev.load_lfw(lfw_root)
    calls = []

    def counting(image):
        calls.append(1)
        return aligner(image)

    cache = tmp_path / "c.npz"
    crops, ok = ev.compute_crops(lfw.paths, counting, cache)
    assert crops.shape == (60, 112, 112, 3) and ok.all() and len(calls) == 60
    again, ok2 = ev.compute_crops(lfw.paths, counting, cache)
    assert len(calls) == 60  # served from the cache
    assert np.array_equal(crops, again)
    crops3, ok3 = ev.compute_crops(lfw.paths[:3], lambda img: None, None)
    assert not ok3.any() and crops3.sum() == 0


def test_end_to_end_scores_a_good_model_high_and_a_random_one_low(lfw_root) -> None:
    lfw = ev.load_lfw(lfw_root)
    crops, ok = ev.compute_crops(lfw.paths, aligner)
    good = ev.score_lfw_end_to_end(fake_embedder, lfw, crops, ok)
    bad = ev.score_lfw_end_to_end(random_embedder, lfw, crops, ok)
    assert good["accuracy"] > 0.95 and good["detection_rate"] == 1.0
    assert bad["accuracy"] < 0.7
    assert good["tar_at_far_all_pairs"]["0.001"] == 1.0
    assert good["tar_at_far_all_pairs"]["0.0001"] is None  # 1,700 strangers cannot resolve 1e-4
    assert -1.0 <= good["threshold"] <= 1.0


def test_photos_without_a_face_count_as_misses(lfw_root) -> None:
    lfw = ev.load_lfw(lfw_root)
    crops, ok = ev.compute_crops(lfw.paths, aligner)
    ok = ok.copy()
    ok[: len(ok) // 2] = False  # half of the photos found no face
    result = ev.score_lfw_end_to_end(fake_embedder, lfw, crops, ok)
    assert result["detection_rate"] == 0.5
    assert result["pairs_with_both_faces"] < 0.5
    assert result["accuracy"] < 0.85  # the "same" pairs with a missing face are all wrong


def test_degrade_keeps_the_shape_and_removes_detail() -> None:
    rng = np.random.default_rng(1)
    crops = rng.integers(0, 256, size=(3, 112, 112, 3), dtype=np.uint8)
    out = ev.degrade(crops, 28)
    assert out.shape == crops.shape and out.dtype == np.uint8
    assert out.std() < 0.5 * crops.std()


def test_lowres_sweep_reports_every_size(lfw_root, monkeypatch) -> None:
    monkeypatch.setattr(ev, "LOWRES_PAIRS", 40)
    lfw = ev.load_lfw(lfw_root)
    crops, ok = ev.compute_crops(lfw.paths, aligner)
    result = ev.score_lowres(fake_embedder, lfw, crops, ok)
    assert list(result) == ["112", "56", "40", "28"]
    assert result["112"] > 0.9  # colour survives shrinking, so the fake model barely suffers


def test_course_set_scores_labelled_pairs(tmp_path) -> None:
    rng = np.random.default_rng(2)
    (tmp_path / "verification_data").mkdir()
    for i in range(12):
        cv2.imwrite(str(tmp_path / "verification_data" / f"{i}.png"), _photo(i % 4, 64, rng))
    rows = []
    for k in range(40):
        a = k % 12
        same = k % 2 == 0
        b = (a + 4) % 12 if same else (a + 1) % 12  # i and i + 4 share a colour
        rows.append(f"verification_data/{a}.png verification_data/{b}.png {int(same)}")
    (tmp_path / "verification_pairs_val.txt").write_text("\n".join(rows))
    result = ev.score_course_set(fake_embedder, tmp_path)
    assert result["pairs"] == 40 and result["auc"] > 0.95 and result["accuracy"] > 0.9
    with pytest.raises(ev.EvalError, match="not found"):
        ev.score_course_set(fake_embedder, tmp_path / "missing")


def test_latency_is_measured() -> None:
    result = ev.measure_latency(fake_embedder, runs=5, warmup=1)
    assert 0 < result["median_ms"] <= result["p95_ms"] * 1.0001


def _write_bin(path, count=60):
    rng = np.random.default_rng(3)
    images, same = [], []
    for k in range(count):
        p = k % 10
        match = k % 2 == 0
        q = p if match else (p + 3) % 10
        for person in (p, q):
            ok, buf = cv2.imencode(".png", _photo(person, 112, rng))
            images.append(buf.tobytes())
        same.append(match)
    path.write_bytes(pickle.dumps((images, same)))


def test_benchmark_files_are_loaded_and_scored(tmp_path) -> None:
    _write_bin(tmp_path / "lfw.bin")
    bench = bm.load_benchmark(tmp_path / "lfw.bin")
    assert bench.images.shape == (120, 112, 112, 3) and bench.pairs == 60
    assert bm.find_benchmarks(tmp_path) == [tmp_path / "lfw.bin"]
    score = bm.score_benchmark(fake_embedder, bench)
    assert score["accuracy"] > 0.95 and score["auc"] > 0.95 and score["pairs"] == 60
    assert bm.score_benchmark(random_embedder, bench)["accuracy"] < 0.75


def test_benchmark_with_the_wrong_image_size_is_refused(tmp_path) -> None:
    ok, buf = cv2.imencode(".png", np.zeros((64, 64, 3), np.uint8))
    (tmp_path / "x.bin").write_bytes(pickle.dumps(([buf.tobytes()] * 2, [True])))
    with pytest.raises(ValueError, match="112 x 112"):
        bm.load_benchmark(tmp_path / "x.bin")


def test_full_evaluation_writes_results_and_a_table(lfw_root, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ev, "LOWRES_PAIRS", 40)
    bins = tmp_path / "bins"
    bins.mkdir()
    _write_bin(bins / "lfw.bin")
    model_file = tmp_path / "good.onnx"
    model_file.write_bytes(b"x" * 2_500_000)
    messages = []
    results = ev.evaluate_models(
        {"good": fake_embedder, "random": random_embedder},
        bins_dir=bins,
        lfw_dir=lfw_root,
        aligner=aligner,
        out_dir=tmp_path / "out",
        model_files={"good": model_file},
        progress=messages.append,
    )
    good, rand = results["models"]["good"], results["models"]["random"]
    assert good["benchmarks"]["lfw"]["accuracy"] > rand["benchmarks"]["lfw"]["accuracy"]
    assert good["lfw_end_to_end"]["accuracy"] > rand["lfw_end_to_end"]["accuracy"]
    assert good["file_mb"] == 2.5 and "file_mb" not in rand
    saved = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert set(saved["models"]) == {"good", "random"}
    table = ev.format_table(results)
    assert table.splitlines()[0].startswith("| model | lfw |")
    assert "| good |" in table and "| random |" in table and "n/a" in table
    assert any("faces found" in m for m in messages)


def test_missing_data_is_skipped_not_fatal(tmp_path) -> None:
    results = ev.evaluate_models(
        {"good": fake_embedder}, bins_dir=tmp_path, out_dir=tmp_path / "o", progress=lambda m: None
    )
    assert "benchmarks" not in results["models"]["good"]
    assert "latency_1_thread" in results["models"]["good"]


def test_legacy_embedder_wraps_the_old_recognizer(monkeypatch) -> None:
    seen = []

    class Fake:
        def extract_embedding(self, face_bgr):
            seen.append(face_bgr[0, 0].tolist())
            return np.array([3.0, 4.0])

    pkg = types.ModuleType("backend")
    mod = types.ModuleType("backend.face_recognizer")
    mod.FaceRecognizer = Fake
    monkeypatch.setitem(sys.modules, "backend", pkg)
    monkeypatch.setitem(sys.modules, "backend.face_recognizer", mod)
    embed = ev.legacy_embedder()
    rgb = np.zeros((1, 112, 112, 3), np.uint8)
    rgb[..., 0] = 200  # red
    out = embed(rgb)
    assert seen == [[0, 0, 200]]  # the old code expects BGR
    np.testing.assert_allclose(out, [[0.6, 0.8]], atol=1e-6)
