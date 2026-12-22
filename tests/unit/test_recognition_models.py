"""Backbones and margin heads: shapes, sizes, and the margin maths against a plain NumPy version."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from faceguard.models.backbones import (  # noqa: E402
    EMBED_DIM,
    INPUT_SIZE,
    build_backbone,
    count_parameters,
)
from faceguard.models.heads import AdaFaceHead, ArcFaceHead, build_head  # noqa: E402


@pytest.mark.parametrize(
    ("name", "low", "high"),
    [("mobilefacenet", 0.9e6, 1.5e6), ("ir50", 40e6, 46e6), ("ir101", 62e6, 68e6)],
)
def test_backbone_output_shape_and_size(name: str, low: float, high: float) -> None:
    model = build_backbone(name).eval()
    x = torch.randn(2, 3, INPUT_SIZE, INPUT_SIZE)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, EMBED_DIM)
    assert torch.isfinite(out).all()
    # Parameter counts are published for these designs; a wrong layer count shows up here.
    assert low <= count_parameters(model) <= high


def test_ir101_is_deeper_than_ir50() -> None:
    assert count_parameters(build_backbone("ir101")) > count_parameters(build_backbone("ir50"))


def test_unknown_names_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown backbone"):
        build_backbone("vgg")
    with pytest.raises(ValueError, match="unknown head"):
        build_head("softmax", 8, 4)


def test_embedding_depends_on_the_input() -> None:
    model = build_backbone("mobilefacenet")
    model.train()  # batch statistics make the output depend on the whole batch
    a = model(torch.randn(4, 3, INPUT_SIZE, INPUT_SIZE))
    b = model(torch.randn(4, 3, INPUT_SIZE, INPUT_SIZE))
    assert not torch.allclose(a, b)


# ── margin maths against NumPy ────────────────────────────────────────────────────────────


def numpy_arcface(emb: np.ndarray, w: np.ndarray, labels: np.ndarray, s: float, m: float):
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    k = w / np.linalg.norm(w, axis=1, keepdims=True)
    cos = np.clip(e @ k.T, -1 + 1e-3, 1 - 1e-3)
    out = cos.copy()
    for i, y in enumerate(labels):
        theta = math.acos(cos[i, y])
        if theta + m < math.pi:
            out[i, y] = math.cos(theta + m)
        else:
            out[i, y] = cos[i, y] - math.sin(math.pi - m) * m
    return s * out


def numpy_adaface(emb, w, labels, s, m, h, mean, std):
    norms = np.clip(np.linalg.norm(emb, axis=1), 0.001, 100.0)
    q = np.clip((norms - mean) / (std + 1e-3) * h, -1, 1)
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    k = w / np.linalg.norm(w, axis=1, keepdims=True)
    cos = np.clip(e @ k.T, -1 + 1e-3, 1 - 1e-3)
    out = cos.copy()
    for i, y in enumerate(labels):
        theta = np.clip(math.acos(cos[i, y]) - m * q[i], 1e-3, math.pi - 1e-3)
        out[i, y] = math.cos(theta) - (m + m * q[i])
    return s * out


def _batch(seed: int = 0, n: int = 6, dim: int = 16, classes: int = 5):
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(n, dim)).astype(np.float32) * 3
    labels = rng.integers(0, classes, size=n)
    return emb, labels


def test_arcface_matches_numpy() -> None:
    emb, labels = _batch()
    head = ArcFaceHead(16, 5, scale=30.0, margin=0.5)
    got = head(torch.from_numpy(emb), torch.from_numpy(labels)).detach().numpy()
    want = numpy_arcface(emb, head.weight.detach().numpy(), labels, 30.0, 0.5)
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_arcface_margin_lowers_only_the_true_class_logit() -> None:
    emb, labels = _batch(seed=1)
    head = ArcFaceHead(16, 5, scale=1.0, margin=0.5)
    with_margin = head(torch.from_numpy(emb), torch.from_numpy(labels))
    cos = head.cosine(torch.from_numpy(emb))
    mask = torch.nn.functional.one_hot(torch.from_numpy(labels), 5).bool()
    assert torch.allclose(with_margin[~mask], cos[~mask])
    assert (with_margin[mask] < cos[mask]).all()


def test_arcface_keeps_the_logit_monotone_beyond_pi_minus_m() -> None:
    # A true class at an angle where theta + m would pass pi must not get a *higher* logit.
    head = ArcFaceHead(2, 2, scale=1.0, margin=0.5)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    far = torch.tensor([[-1.0, 0.01]])  # almost opposite to class 0
    logit = head(far, torch.tensor([0]))[0, 0]
    assert logit < head.cosine(far)[0, 0]


def test_adaface_matches_numpy_and_updates_running_stats() -> None:
    emb, labels = _batch(seed=2)
    head = AdaFaceHead(16, 5, scale=30.0, margin=0.4, h=0.333, momentum=0.01)
    mean0, std0 = head.batch_mean.item(), head.batch_std.item()
    head.eval()  # in eval mode the statistics stay fixed
    got = head(torch.from_numpy(emb), torch.from_numpy(labels)).detach().numpy()
    want = numpy_adaface(emb, head.weight.detach().numpy(), labels, 30.0, 0.4, 0.333, mean0, std0)
    np.testing.assert_allclose(got, want, atol=1e-4)
    assert head.batch_mean.item() == mean0

    head.train()
    head(torch.from_numpy(emb), torch.from_numpy(labels))
    norms = np.linalg.norm(emb, axis=1)
    assert head.batch_mean.item() == pytest.approx(0.99 * mean0 + 0.01 * norms.mean(), rel=1e-5)
    assert head.batch_std.item() != std0


def test_adaface_gives_sharp_images_a_bigger_margin() -> None:
    # Same direction, different length: the longer embedding (higher quality) must see a lower
    # true-class logit, because its margin is larger.
    head = AdaFaceHead(4, 3, scale=1.0, margin=0.4, h=1.0).eval()
    with torch.no_grad():
        head.batch_mean.fill_(10.0)
        head.batch_std.fill_(5.0)
    direction = torch.tensor([[1.0, 0.5, 0.0, 0.0]])
    direction = direction / direction.norm()
    labels = torch.tensor([0])
    short = head(direction * 5.0, labels)[0, 0]
    long = head(direction * 15.0, labels)[0, 0]
    assert long < short


@pytest.mark.parametrize("name", ["arcface", "adaface"])
def test_head_can_overfit_a_tiny_problem(name: str) -> None:
    torch.manual_seed(0)
    x = torch.randn(20, 8)
    y = torch.arange(20) % 4
    net = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.ReLU(), torch.nn.Linear(64, 16))
    head = build_head(name, 16, 4, scale=16.0, margin=0.2)
    params = list(net.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params, lr=0.2, momentum=0.9)
    losses = []
    for _ in range(200):
        loss = torch.nn.functional.cross_entropy(head(net(x), y), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0]
    plain = head.scale * head.cosine(net(x))
    assert (plain.argmax(1) == y).float().mean() >= 0.95
