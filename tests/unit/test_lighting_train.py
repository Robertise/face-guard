"""The learned enhancer: network, losses, a short training run, export, and the evaluation."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from faceguard.eval.lighting import (  # noqa: E402
    PairSet,
    evaluate_lighting,
    format_lighting_table,
    pick_method,
    select_pairs,
)
from faceguard.eval.recognition import EvalError, LfwData  # noqa: E402
from faceguard.lighting import auto_gamma, degrade  # noqa: E402
from faceguard.models.zerodce import CurveNet, count_parameters  # noqa: E402
from faceguard.train.lighting import (  # noqa: E402
    LightingTrainConfig,
    color_constancy_loss,
    exposure_loss,
    random_exposure,
    smoothness_loss,
    spatial_consistency_loss,
    train_lighting,
)


def crops(n: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:112, 0:112]
    out = []
    for _ in range(n):
        level = rng.uniform(100, 160)
        base = level + 30 * np.sin(xx / rng.uniform(8, 20)) * np.cos(yy / rng.uniform(8, 20))
        out.append(np.clip(np.stack([base, base * 0.95, base * 0.9], -1), 0, 255))
    return np.stack(out).astype(np.uint8)


# ── The network ────────────────────────────────────────────────────────────────────────────


def test_network_is_about_ten_thousand_weights_and_keeps_the_shape():
    net = CurveNet()
    assert 8_000 < count_parameters(net) < 14_000
    x = torch.rand(2, 3, 112, 112)
    enhanced, a = net(x)
    assert enhanced.shape == x.shape and a.shape == x.shape
    assert a.abs().max() <= 1.0


def test_the_curve_keeps_values_inside_zero_one_and_keeps_their_order():
    net = CurveNet()
    x = torch.rand(1, 3, 32, 32)
    enhanced, _ = net(x)
    assert enhanced.min() >= 0 and enhanced.max() <= 1
    # one curve with the same A everywhere never swaps two brightness levels
    flat = torch.linspace(0.01, 0.99, 50).view(1, 1, 1, 50).repeat(1, 3, 4, 1)
    out, _ = net(flat)
    assert (out[0, 0, 0, 1:] >= out[0, 0, 0, :-1] - 1e-6).all()


def test_network_arguments_are_checked():
    with pytest.raises(ValueError):
        CurveNet(width=2)
    with pytest.raises(ValueError):
        CurveNet(iterations=0)


# ── The four losses ────────────────────────────────────────────────────────────────────────


def test_exposure_loss_is_zero_at_the_target_and_grows_away_from_it():
    on_target = torch.full((1, 3, 32, 32), 0.6)
    assert exposure_loss(on_target, 0.6, 16).item() == pytest.approx(0.0, abs=1e-8)
    assert exposure_loss(torch.full((1, 3, 32, 32), 0.1), 0.6, 16) > 0.2
    assert exposure_loss(torch.full((1, 3, 32, 32), 0.95), 0.6, 16) > 0.1


def test_colour_constancy_loss_is_zero_for_grey_and_positive_for_a_cast():
    grey = torch.full((1, 3, 8, 8), 0.4)
    assert color_constancy_loss(grey).item() == pytest.approx(0.0, abs=1e-9)
    cast = grey.clone()
    cast[:, 0] = 0.8
    assert color_constancy_loss(cast).item() > 0.1


def test_smoothness_loss_is_zero_for_a_flat_map_and_positive_for_a_noisy_one():
    assert smoothness_loss(torch.zeros(1, 3, 8, 8)).item() == 0.0
    assert smoothness_loss(torch.rand(1, 3, 8, 8)).item() > 0.05


def test_spatial_loss_is_zero_when_nothing_changed_and_positive_when_edges_flatten():
    x = torch.rand(1, 3, 32, 32)
    assert spatial_consistency_loss(x, x).item() == pytest.approx(0.0, abs=1e-9)
    flat = torch.full_like(x, 0.5)
    assert spatial_consistency_loss(flat, x).item() > 0.0


def test_random_exposure_darkens_brightens_or_keeps_by_the_given_shares():
    cfg = LightingTrainConfig(p_dark=0.5, p_bright=0.4)
    x = torch.full((2000, 3, 8, 8), 0.5)
    out = random_exposure(x, cfg, torch.Generator().manual_seed(0))
    mean = out.mean(dim=(1, 2, 3))
    assert 0.45 < (mean < 0.45).float().mean() < 0.55  # about half are made dark
    assert 0.33 < (mean > 0.55).float().mean() < 0.47  # about 40% are made bright
    assert 0.05 < ((mean >= 0.45) & (mean <= 0.55)).float().mean() < 0.15


def test_training_config_is_checked():
    for kwargs in ({"steps": 0}, {"batch_size": 0}, {"p_dark": 0.7, "p_bright": 0.5}):
        with pytest.raises(ValueError):
            LightingTrainConfig(**kwargs)


# ── Training and export ────────────────────────────────────────────────────────────────────


def test_training_lowers_the_exposure_error_and_writes_the_files(tmp_path):
    cfg = LightingTrainConfig(steps=60, batch_size=8, lr=5e-4, seed=1)
    lines = []
    ckpt = train_lighting(crops(), tmp_path, cfg, device="cpu", log=lines.append)
    assert ckpt.name == "last.pt" and (tmp_path / "history.json").is_file()
    assert lines and lines[-1].startswith("step 60/60")
    state = torch.load(ckpt, weights_only=True)
    net = CurveNet(cfg.width, cfg.iterations)
    net.load_state_dict(state["model"])
    dark = torch.from_numpy(degrade(crops(1)[0], 0.1)).permute(2, 0, 1)[None].float() / 255
    fresh_error = exposure_loss(CurveNet()(dark)[0], 0.6, 16)
    trained_error = exposure_loss(net(dark)[0], 0.6, 16)
    assert trained_error < fresh_error


def test_training_is_repeatable_with_the_same_seed(tmp_path):
    cfg = LightingTrainConfig(steps=5, batch_size=4, seed=3)
    a = train_lighting(crops(), tmp_path / "a", cfg, device="cpu")
    b = train_lighting(crops(), tmp_path / "b", cfg, device="cpu")
    wa = torch.load(a, weights_only=True)["model"]
    wb = torch.load(b, weights_only=True)["model"]
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_training_rejects_bad_images(tmp_path):
    with pytest.raises(ValueError, match="uint8 RGB"):
        train_lighting(np.zeros((4, 8, 8), np.uint8), tmp_path)
    with pytest.raises(ValueError, match="uint8 RGB"):
        train_lighting(np.zeros((4, 8, 8, 3), np.float32), tmp_path)


def test_export_matches_the_torch_model(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from faceguard.stages.lighting import OnnxEnhancer
    from faceguard.train.lighting import export_lighting_onnx

    ckpt = train_lighting(crops(), tmp_path, LightingTrainConfig(steps=3, batch_size=4), "cpu")
    onnx_path = export_lighting_onnx(ckpt, tmp_path / "lighting.onnx")
    assert onnx_path.is_file() and ort is not None
    enhancer = OnnxEnhancer(onnx_path)
    image = degrade(crops(1)[0], 0.1)
    out = enhancer(image)
    assert out.shape == image.shape and out.dtype == np.uint8
    net = CurveNet()
    net.load_state_dict(torch.load(ckpt, weights_only=True)["model"])
    net.eval()
    with torch.no_grad():
        expected = net(torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255)[0]
    expected = (expected[0].permute(1, 2, 0).numpy() * 255).round()
    assert np.abs(out.astype(float) - expected).max() <= 1.0


# ── The evaluation ─────────────────────────────────────────────────────────────────────────


def fake_lfw(n_images: int = 80) -> tuple[LfwData, np.ndarray, np.ndarray]:
    """Images 2k and 2k+1 are two photos of person k: same-person pairs share brightness."""
    rng = np.random.default_rng(0)
    names = [f"p{i // 2}" for i in range(n_images)]
    pairs, same = [], []
    for k in range(n_images // 2):
        pairs.append((2 * k, 2 * k + 1))
        same.append(True)
        other = (2 * k + 2 + 2 * int(rng.integers(0, n_images // 2 - 1))) % n_images
        pairs.append((2 * k, other))
        same.append(False)
    base = crops(n_images // 2, seed=5)
    images = np.repeat(base, 2, axis=0)
    lfw = LfwData([], names, np.array(pairs), np.array(same))
    return lfw, images, np.ones(n_images, dtype=bool)


def feature_embedder(batch: np.ndarray) -> np.ndarray:
    """A stand-in recognizer: the 8 x 8 thumbnail, so it needs no model file."""
    small = batch.reshape(len(batch), 8, 14, 8, 14, 3).mean(axis=(2, 4)).reshape(len(batch), -1)
    small = small - small.mean(axis=1, keepdims=True)
    return (small / np.maximum(np.linalg.norm(small, axis=1, keepdims=True), 1e-9)).astype(
        np.float32
    )


def test_select_pairs_is_balanced_and_needs_enough_pairs():
    lfw, images, ok = fake_lfw()
    pairs = select_pairs(lfw, ok, 20)
    assert len(pairs.same) == 20 and pairs.same.sum() == 10
    assert set(pairs.images) <= set(range(len(images)))
    with pytest.raises(EvalError, match="usable pairs"):
        select_pairs(lfw, ok, 1000)
    ok[:] = False
    with pytest.raises(EvalError):
        select_pairs(lfw, ok, 20)


def test_evaluation_structure_and_a_working_fix_beats_doing_nothing():
    lfw, images, ok = fake_lfw()
    pairs = select_pairs(lfw, ok, 40)
    results = evaluate_lighting(
        feature_embedder,
        images,
        pairs,
        {"gamma": auto_gamma},
        conditions=(("dark_strong", 0.1),),
        flip=False,
    )
    assert set(results["conditions"]) == {"clean", "dark_strong"}
    row = results["conditions"]["dark_strong"]
    assert set(row["methods"]) == {"none", "gamma"}
    assert row["gate_triggered"] > 0.9 and results["conditions"]["clean"]["gate_triggered"] == 0.0
    for cond in results["conditions"].values():
        for summary in cond["methods"].values():
            assert 0.0 <= summary["accuracy"] <= 1.0 and 0.0 <= summary["auc"] <= 1.0
    clean = results["conditions"]["clean"]["methods"]
    assert clean["none"]["accuracy"] > 0.9
    # on clean faces the gate stays quiet, so a method changes nothing there
    assert clean["gamma"] == clean["none"]
    assert "dark_strong" in format_lighting_table(results)


def test_threshold_is_fixed_on_clean_pairs():
    lfw, images, ok = fake_lfw()
    pairs = select_pairs(lfw, ok, 40)
    results = evaluate_lighting(
        feature_embedder, images, pairs, {}, conditions=(("dark_extreme", 0.02),)
    )
    clean_acc = results["conditions"]["clean"]["methods"]["none"]["accuracy"]
    assert clean_acc >= 0.95  # the threshold was picked on exactly these pairs


def test_pairset_images_are_unique_and_sorted():
    pairs = PairSet(np.array([3, 1]), np.array([1, 2]), np.array([True, False]))
    assert pairs.images.tolist() == [1, 2, 3]


def _fake_results(none_bad: float, gamma_bad: float, gamma_clean: float, clean_none=0.95):
    def row(n, g):
        return {"methods": {"none": {"accuracy": n}, "gamma": {"accuracy": g}}}

    return {
        "conditions": {
            "clean": row(clean_none, gamma_clean),
            "dark": row(none_bad, gamma_bad),
            "bright": row(none_bad, gamma_bad),
        }
    }


def test_pick_method_ships_a_method_only_if_it_helps_and_costs_little():
    assert pick_method(_fake_results(0.6, 0.8, 0.95))["chosen"] == "gamma"
    assert pick_method(_fake_results(0.6, 0.605, 0.95))["chosen"] == "none"  # not worth it
    assert pick_method(_fake_results(0.6, 0.8, 0.90))["chosen"] == "none"  # hurts clean faces
    assert pick_method(_fake_results(0.6, 0.8, 0.945))["chosen"] == "gamma"  # within tolerance
