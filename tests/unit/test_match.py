import numpy as np
import pytest

from faceguard.core.match import best_match, cosine_scores


def _unit(*v):
    v = np.array(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_cosine_scores_are_dot_products_of_normalised_vectors() -> None:
    gallery = np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, 0.0]])
    np.testing.assert_allclose(
        cosine_scores(np.array([5.0, 0.0]), gallery), [1.0, 0.0, -1.0], atol=1e-6
    )


def test_best_match_accepts_the_closest_face_above_the_threshold() -> None:
    gallery = np.stack([_unit(1, 0, 0), _unit(0, 1, 0), _unit(0.9, 0.1, 0)])
    result = best_match(_unit(1, 0.05, 0), gallery, ["ann", "bob", "ann"], threshold=0.9)
    assert result.accepted and result.label == "ann" and result.index in (0, 2)
    assert result.score > 0.99


def test_best_match_rejects_a_stranger_but_still_reports_the_score() -> None:
    gallery = np.stack([_unit(1, 0, 0), _unit(0, 1, 0)])
    result = best_match(_unit(0, 0, 1), gallery, ["ann", "bob"], threshold=0.5)
    assert not result.accepted
    assert result.label is None
    assert result.score == pytest.approx(0.0, abs=1e-6)


def test_the_threshold_is_inclusive() -> None:
    gallery = np.array([[1.0, 0.0]])
    assert best_match(np.array([1.0, 0.0]), gallery, ["a"], threshold=1.0).accepted


def test_empty_gallery_matches_nobody() -> None:
    result = best_match(np.ones(4), np.zeros((0, 4)), [], threshold=0.0)
    assert result.label is None and not result.accepted and result.index is None


def test_mismatched_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="different model"):
        cosine_scores(np.ones(4), np.ones((2, 5)))
    with pytest.raises(ValueError, match="labels"):
        best_match(np.ones(2), np.ones((2, 2)), ["a"], 0.1)
