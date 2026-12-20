"""Verification scoring on made-up similarities and embeddings, where the answers are known."""

from __future__ import annotations

import io
import pickle

import numpy as np
import pytest

from faceguard.eval import verification as ver


def _separable(n: int = 400, gap: float = 0.4, seed: int = 0):
    rng = np.random.default_rng(seed)
    same = np.tile([True, False], n // 2)
    sims = np.where(same, rng.uniform(0.3 + gap / 2, 0.9, n), rng.uniform(-0.5, 0.3 - gap / 2, n))
    return sims, same


def test_kfold_accuracy_is_perfect_when_the_classes_do_not_overlap() -> None:
    sims, same = _separable()
    result = ver.kfold_accuracy(sims, same)
    assert result.accuracy == 1.0
    assert result.std == 0.0
    assert 0.1 < result.threshold < 0.5  # inside the gap


def test_kfold_accuracy_is_near_chance_for_random_scores() -> None:
    rng = np.random.default_rng(1)
    same = np.tile([True, False], 1000)
    result = ver.kfold_accuracy(rng.uniform(-1, 1, 2000), same)
    assert 0.45 < result.accuracy < 0.56


def test_kfold_picks_the_threshold_on_other_folds_only() -> None:
    # Fold 0 is flipped (same pairs score low). Training folds 1..9 say "high = same", so fold 0
    # must be scored wrong: accuracy there is 0, the mean over folds is 0.9.
    sims, same = _separable(200)
    sims = sims.copy()
    sims[:20] = np.where(same[:20], -0.9, 0.9)
    result = ver.kfold_accuracy(sims, same)
    assert result.accuracy == pytest.approx(0.9, abs=0.01)


def test_kfold_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="equal length"):
        ver.kfold_accuracy(np.zeros(10), np.zeros(9, dtype=bool))
    with pytest.raises(ValueError, match="at least 10"):
        ver.kfold_accuracy(np.zeros(5), np.zeros(5, dtype=bool))


def _brute_tar(pos, neg, far):
    # accept when sim > t; the smallest t that lets at most far*N strangers through
    candidates = np.concatenate([[-np.inf], np.sort(neg)])
    for t in candidates:
        if np.sum(neg > t) <= far * len(neg):
            return float(np.mean(pos > t))
    return 0.0


def test_tar_at_far_matches_brute_force() -> None:
    rng = np.random.default_rng(2)
    pos = rng.normal(0.6, 0.2, 300)
    neg = rng.normal(0.0, 0.2, 5000)
    got = ver.tar_at_far(pos, neg, (1e-2, 1e-3))
    assert got[1e-2] == pytest.approx(_brute_tar(pos, neg, 1e-2))
    assert got[1e-3] == pytest.approx(_brute_tar(pos, neg, 1e-3))
    assert got[1e-3] <= got[1e-2]


def test_tar_at_far_refuses_to_report_what_it_cannot_measure() -> None:
    result = ver.tar_at_far(np.array([0.9]), np.linspace(-1, 0, 500), (1e-2, 1e-4))
    assert result[1e-2] == 1.0
    assert result[1e-4] is None  # one stranger in 10,000 needs 10,000 negatives


def test_auc_and_eer_on_known_cases() -> None:
    assert ver.auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
    assert ver.auc(np.array([0.1]), np.array([0.9])) == 0.0
    assert ver.auc(np.array([0.5]), np.array([0.5])) == 0.5  # a tie counts half
    rng = np.random.default_rng(3)
    pos, neg = rng.normal(0.5, 0.2, 400), rng.normal(0.0, 0.2, 400)
    brute = np.mean([p > n for p in pos for n in neg])
    assert ver.auc(pos, neg) == pytest.approx(brute, abs=1e-3)
    assert ver.eer(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 0.0
    assert ver.eer(pos, neg) == pytest.approx(0.1, abs=0.04)  # d' = 2.5 -> about 10 percent


def test_pair_similarities_are_cosines() -> None:
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    b = np.array([[3.0, 0.0], [0.0, -5.0]])
    np.testing.assert_allclose(ver.pair_similarities(a, b), [1.0, -1.0], atol=1e-6)


def test_all_pairs_histograms_count_every_pair_once() -> None:
    rng = np.random.default_rng(4)
    emb = rng.normal(size=(60, 8)).astype(np.float32)
    labels = rng.integers(0, 6, size=60)
    pos_hist, neg_hist = ver.all_pairs_histograms(emb, labels, block=16)
    same = labels[:, None] == labels[None, :]
    upper = np.triu(np.ones_like(same), k=1).astype(bool)
    assert pos_hist.sum() == (same & upper).sum()
    assert neg_hist.sum() == (~same & upper).sum()


def test_histogram_tar_agrees_with_the_exact_value() -> None:
    rng = np.random.default_rng(5)
    centres = rng.normal(size=(40, 16))
    labels = np.repeat(np.arange(40), 25)
    emb = centres[labels] + rng.normal(scale=1.2, size=(1000, 16))
    pos_hist, neg_hist = ver.all_pairs_histograms(emb, labels, block=300)
    got = ver.tar_at_far_from_histograms(pos_hist, neg_hist, (1e-2, 1e-3))
    unit = ver.l2_normalize(emb)
    sims = unit @ unit.T
    same = labels[:, None] == labels[None, :]
    upper = np.triu(np.ones_like(same), k=1).astype(bool)
    pos, neg = sims[same & upper], sims[~same & upper]
    exact = ver.tar_at_far(pos, neg, (1e-2, 1e-3))
    assert got[1e-2] == pytest.approx(exact[1e-2], abs=0.01)
    assert got[1e-3] == pytest.approx(exact[1e-3], abs=0.02)


def test_histogram_tar_is_none_when_far_is_below_resolution() -> None:
    pos_hist = np.zeros(ver.HIST_BINS, dtype=np.int64)
    neg_hist = np.zeros(ver.HIST_BINS, dtype=np.int64)
    pos_hist[15000] = 10
    neg_hist[5000] = 100
    assert ver.tar_at_far_from_histograms(pos_hist, neg_hist, (1e-4,)) == {1e-4: None}


# ── benchmark files ──────────────────────────────────────────────────────────────────────


def _bin(bins, issame) -> io.BytesIO:
    buffer = io.BytesIO()
    pickle.dump((bins, issame), buffer)
    return buffer


def test_load_bin_reads_pairs(tmp_path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(_bin([b"a", b"b", b"c", b"d"], [True, False]).getvalue())
    images, same = ver.load_bin(path, lambda raw: np.frombuffer(raw, dtype=np.uint8))
    assert len(images) == 4
    assert same.tolist() == [True, False]


def test_load_bin_accepts_numpy_encoded_images(tmp_path) -> None:
    path = tmp_path / "x.bin"
    bins = [np.frombuffer(b"ab", dtype=np.uint8), np.frombuffer(b"cd", dtype=np.uint8)]
    path.write_bytes(_bin(bins, [np.bool_(True)]).getvalue())
    images, same = ver.load_bin(path, lambda raw: np.frombuffer(raw, dtype=np.uint8))
    assert bytes(images[0]) == b"ab"
    assert same.tolist() == [True]


def test_load_bin_refuses_a_pickle_that_would_run_code(tmp_path) -> None:
    class Evil:
        def __reduce__(self):
            import os

            return (os.system, ("echo pwned",))

    path = tmp_path / "evil.bin"
    path.write_bytes(pickle.dumps((Evil(), [True])))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        ver.load_bin(path, lambda raw: raw)


def test_load_bin_checks_the_pair_count(tmp_path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(_bin([b"a", b"b", b"c"], [True, False]).getvalue())
    with pytest.raises(ValueError, match="need 2 per pair"):
        ver.load_bin(path, lambda raw: raw)


def test_threshold_from_histogram_lets_through_the_requested_fraction() -> None:
    rng = np.random.default_rng(6)
    emb = rng.normal(size=(300, 12))
    labels = np.arange(300) // 3
    pos_hist, neg_hist = ver.all_pairs_histograms(emb, labels, block=100)
    threshold = ver.thresholds_at_far_from_histograms(neg_hist, (1e-2,))[1e-2]
    unit = ver.l2_normalize(emb)
    sims = unit @ unit.T
    different = labels[:, None] != labels[None, :]
    upper = np.triu(np.ones_like(different), k=1).astype(bool)
    neg = sims[different & upper]
    assert np.mean(neg >= threshold) <= 1e-2 + 1e-3
    assert np.mean(neg >= threshold - 0.01) > 1e-2 - 1e-3  # and it is not far too strict
    assert ver.thresholds_at_far_from_histograms(neg_hist, (1e-9,)) == {1e-9: None}


def test_tar_at_far_never_accepts_ties_with_the_threshold() -> None:
    # 1,000 strangers all score exactly 0.5. Accepting a pair at 0.5 would let all of them in
    # (FAR 100 percent), so a same-person pair at 0.5 must be rejected at FAR 1 percent.
    neg = np.full(1000, 0.5)
    pos = np.array([0.5, 0.5, 0.9, 0.9])
    assert ver.tar_at_far(pos, neg, (1e-2,))[1e-2] == 0.5


def test_histogram_tar_counts_the_boundary_exactly() -> None:
    # 1,000 strangers: 10 at a high similarity, 990 low. At FAR 1 percent exactly those 10 may
    # pass, so the threshold falls just above the 990 and a same-person pair at 7,000 is accepted.
    pos_hist = np.zeros(ver.HIST_BINS, dtype=np.int64)
    neg_hist = np.zeros(ver.HIST_BINS, dtype=np.int64)
    neg_hist[5000], neg_hist[9000] = 990, 10
    pos_hist[7000], pos_hist[15000] = 1, 3
    assert ver.tar_at_far_from_histograms(pos_hist, neg_hist, (1e-2,)) == {1e-2: 1.0}
    assert ver.tar_at_far_from_histograms(pos_hist, neg_hist, (5e-3,)) == {5e-3: 0.0 + 3 / 4}


def test_kfold_never_lets_the_test_fold_choose_its_own_threshold(monkeypatch) -> None:
    calls = []
    original = ver._best_threshold

    def spy(sims, same):
        calls.append(np.asarray(sims).copy())
        return original(sims, same)

    monkeypatch.setattr(ver, "_best_threshold", spy)
    sims = np.arange(100, dtype=float) / 100  # every pair has a distinct score
    same = np.tile([True, False], 50)
    ver.kfold_accuracy(sims, same)
    assert len(calls) == 10
    for fold, used in enumerate(calls):
        test_scores = sims[fold * 10 : (fold + 1) * 10]
        assert len(used) == 90 and not np.isin(test_scores, used).any()
