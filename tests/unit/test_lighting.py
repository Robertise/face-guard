"""Lighting: gate, classical fixes, exposure simulator, stage, and how crops reach recognition."""

from __future__ import annotations

import numpy as np
import pytest

from faceguard.core import Context, Frame
from faceguard.core.crops import face_crop
from faceguard.lighting import (
    CONDITIONS,
    LightingStats,
    Thresholds,
    auto_gamma,
    can_enrol,
    clahe,
    classify,
    degrade,
    gamma_then_clahe,
    measure,
    too_dark,
)
from faceguard.lighting.stats import face_area, luma
from faceguard.stages.frontend import FaceBox, FrontEndResult
from faceguard.stages.lighting import LightingStage, build_lighting

NO_GATE = Thresholds(refuse_p95=0.0)  # look at the correction alone, however dark the face is


def face(level: int = 130, seed: int = 0) -> np.ndarray:
    """A fake aligned crop: a smooth gradient around ``level`` with a little texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:112, 0:112]
    base = level + 25 * np.sin(xx / 14.0) * np.cos(yy / 18.0)
    img = np.stack([base * 1.05, base, base * 0.9], axis=-1) + rng.normal(0, 3, (112, 112, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


# ── Measuring and the gate ─────────────────────────────────────────────────────────────────


def test_measure_reports_the_median_of_the_face_area():
    stats = measure(np.full((112, 112, 3), 100, dtype=np.uint8))
    assert stats.median == pytest.approx(100.0, abs=0.5)
    assert stats.low_clip == 0 and stats.high_clip == 0


def test_measure_ignores_the_corners():
    img = np.full((112, 112, 3), 120, dtype=np.uint8)
    img[:10, :10] = 0  # a black corner is outside the face area
    assert measure(img).median == pytest.approx(120.0, abs=0.5)
    assert face_area(img).shape[0] < 112


def test_measure_counts_clipped_pixels():
    img = np.full((112, 112, 3), 255, dtype=np.uint8)
    assert measure(img).high_clip == 1.0
    assert measure(np.zeros((112, 112, 3), dtype=np.uint8)).low_clip == 1.0


@pytest.mark.parametrize("bad", [np.zeros((112, 112), np.uint8), np.zeros((9, 9, 3), np.float32)])
def test_measure_rejects_wrong_input(bad):
    with pytest.raises(ValueError, match="RGB uint8"):
        measure(bad)


def test_classify_uses_median_and_clipping():
    thresholds = Thresholds(dark_median=60, bright_median=200, bright_clip=0.25)
    assert classify(LightingStats(59.9, 0, 0, 0, 0), thresholds) == "dark"
    assert classify(LightingStats(60.0, 0, 0, 0, 0), thresholds) == "normal"
    assert classify(LightingStats(200.1, 0, 0, 0, 0), thresholds) == "bright"
    assert classify(LightingStats(150, 0, 0, 0, 0.26), thresholds) == "bright"
    assert classify(LightingStats(150, 0, 0, 0, 0.25), thresholds) == "normal"


def test_a_normally_lit_face_is_not_flagged():
    assert classify(measure(face(130))) == "normal"


# ── The exposure simulator ─────────────────────────────────────────────────────────────────


def test_gain_one_without_noise_changes_nothing():
    img = face()
    assert np.abs(degrade(img, 1.0).astype(int) - img.astype(int)).max() <= 1


def test_less_light_is_darker_and_more_light_is_brighter():
    img = face()
    dark, bright = degrade(img, 0.1), degrade(img, 4.0)
    assert dark.mean() < img.mean() < bright.mean()
    assert degrade(img, 100.0).min() == 255 or degrade(img, 100.0).mean() > 240


def test_noise_is_seeded_and_stronger_in_the_dark():
    img = face()
    a = degrade(img, 0.05, np.random.default_rng(1))
    b = degrade(img, 0.05, np.random.default_rng(1))
    c = degrade(img, 0.05, np.random.default_rng(2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    clean = degrade(img, 0.05)
    assert np.abs(a.astype(float) - clean).mean() > 0.5


def test_gain_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        degrade(face(), 0.0)


def test_the_gate_catches_every_strong_condition_but_not_the_mild_dark_one():
    img = face(130)
    kinds = {name: classify(measure(degrade(img, gain))) for name, gain in CONDITIONS}
    assert kinds["dark_strong"] == kinds["dark_extreme"] == "dark"
    assert kinds["bright_mild"] == kinds["bright_strong"] == "bright"
    # a face at a third of the light is still above the gate: the gate is meant for real trouble
    assert kinds["dark_mild"] == "normal"


def test_torch_and_numpy_degradation_agree():
    torch = pytest.importorskip("torch")
    from faceguard.lighting.degrade import degrade_torch

    img = face()
    for gain in (0.07, 0.4, 3.0):
        expected = degrade(img, gain).astype(np.float32) / 255.0
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255.0
        got = degrade_torch(x, torch.tensor([gain]), noise=False)[0].permute(1, 2, 0).numpy()
        assert np.abs(got - expected).max() <= 1.0 / 255.0 + 1e-6


# ── Classical fixes ────────────────────────────────────────────────────────────────────────


def test_gamma_brings_a_dark_face_up_and_a_bright_face_down():
    dark = degrade(face(130), 0.1)
    bright = degrade(face(130), 2.5)
    fixed_dark, fixed_bright = auto_gamma(dark), auto_gamma(bright)
    assert measure(fixed_dark).median > measure(dark).median + 40
    assert measure(fixed_bright).median < measure(bright).median - 30
    target = 0.45 * 255
    assert abs(measure(fixed_dark).median - target) < 20


def test_gamma_keeps_the_colour_balance():
    img = degrade(face(130), 0.2)
    out = auto_gamma(img)
    before = img[..., 0].astype(float).mean() / max(img[..., 2].astype(float).mean(), 1)
    after = out[..., 0].astype(float).mean() / max(out[..., 2].astype(float).mean(), 1)
    assert after == pytest.approx(before, rel=0.12)


def test_gamma_never_amplifies_more_than_the_gain_cap():
    from faceguard.lighting.methods import MAX_GAIN

    img = np.full((112, 112, 3), 3, dtype=np.uint8)
    out = auto_gamma(img)
    assert out.max() <= 3 * MAX_GAIN + 1


@pytest.mark.parametrize("method", [auto_gamma, clahe, gamma_then_clahe])
def test_methods_keep_shape_and_type(method):
    out = method(degrade(face(), 0.2))
    assert out.shape == (112, 112, 3) and out.dtype == np.uint8


def test_clahe_raises_the_contrast_of_a_flat_image():
    flat = np.clip(face(120).astype(int) // 4 + 90, 0, 255).astype(np.uint8)
    assert luma(clahe(flat)).std() > luma(flat).std()


# ── The stage ──────────────────────────────────────────────────────────────────────────────


def make_ctx(bgr: np.ndarray | None) -> Context:
    front = FrontEndResult(box=FaceBox(0, 0, 10, 10, 0.9), faces_detected=1, aligned=bgr)
    return Context(frame=Frame(image=np.zeros((48, 64, 3), np.uint8)), results={"frontend": front})


def test_normal_light_is_passed_through_untouched():
    out = LightingStage(method="gamma").run(make_ctx(face(130)[:, :, ::-1].copy()))
    assert out.result.condition == "normal" and not out.result.applied
    assert out.result.image is None and out.result.method is None


def test_dark_face_is_corrected_and_returned_as_bgr():
    rgb = degrade(face(130), 0.1)
    stage = LightingStage(method="gamma", thresholds=NO_GATE)
    out = stage.run(make_ctx(rgb[:, :, ::-1].copy()))
    result = out.result
    assert result.condition == "dark" and result.applied and result.method == "gamma"
    assert result.after.median > result.before.median + 40
    # the image is BGR: reversing it gives the RGB correction
    assert np.array_equal(result.image[:, :, ::-1], auto_gamma(rgb))


def test_a_face_in_the_dark_stops_the_run_before_recognition():
    dark = LightingStage().run(make_ctx(degrade(face(130), 0.05)[:, :, ::-1].copy()))
    assert dark.stop == "too_dark" and not dark.result.can_enrol
    normal = LightingStage().run(make_ctx(face(130)[:, :, ::-1].copy()))
    assert normal.stop is None and normal.result.can_enrol
    # a correction method does not reopen the door: noise stays noise when it is brightened
    fixed = LightingStage(method="gamma").run(make_ctx(degrade(face(130), 0.05)[:, :, ::-1].copy()))
    assert fixed.stop == "too_dark" and fixed.result.image is None


def test_the_light_gate_reads_the_bright_end_of_the_face():
    limits = Thresholds()
    # a dark-skinned face in good light: low median, but bright highlights
    stats = LightingStats(median=45.0, p5=15.0, p95=140.0, low_clip=0.0, high_clip=0.0)
    assert not too_dark(stats, limits) and can_enrol(stats, limits)
    dim = LightingStats(median=60.0, p5=30.0, p95=90.0, low_clip=0.0, high_clip=0.0)
    assert not too_dark(dim, limits) and not can_enrol(dim, limits)  # may recognise, not enrol
    assert too_dark(LightingStats(40.0, 20.0, 79.9, 0.0, 0.0), limits)
    assert not too_dark(LightingStats(40.0, 20.0, 80.0, 0.0, 0.0), limits)
    assert can_enrol(LightingStats(40.0, 20.0, 100.0, 0.0, 0.0), limits)


def test_method_none_never_changes_anything():
    rgb = degrade(face(130), 0.1)
    out = LightingStage(method="none").run(make_ctx(rgb[:, :, ::-1].copy()))
    assert out.result.condition == "dark" and not out.result.applied


def test_zerodce_method_uses_the_given_enhancer():
    calls = []

    def fake(rgb):
        calls.append(rgb.shape)
        return np.full_like(rgb, 111)

    stage = LightingStage(method="zerodce", enhancer=fake, thresholds=NO_GATE)
    out = stage.run(make_ctx(degrade(face(), 0.1)[:, :, ::-1].copy()))
    assert calls == [(112, 112, 3)] and (out.result.image == 111).all()


def test_auto_means_the_method_the_evaluation_picked(tmp_path):
    assert LightingStage(method="auto", models_dir=tmp_path).method == "none"
    assert LightingStage(method="zerodce", enhancer=lambda x: x).method == "zerodce"


def test_zerodce_without_a_file_explains_how_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="train lighting"):
        LightingStage(method="zerodce", models_dir=tmp_path)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="unknown lighting method"):
        LightingStage(method="magic")


def test_stage_without_aligned_face_returns_nothing_and_needs_frontend():
    assert LightingStage(method="gamma").run(make_ctx(None)).result is None
    with pytest.raises(RuntimeError, match="frontend"):
        LightingStage(method="gamma").run(Context(frame=Frame(image=np.zeros((4, 4, 3), np.uint8))))


def test_stage_is_registered_with_thresholds_from_config():
    import faceguard.stages  # noqa: F401
    from faceguard.core import REGISTRY

    stage = REGISTRY.build(
        "lighting", "light", {"method": "gamma", "thresholds": {"dark_median": 90}}
    )
    assert stage.thresholds.dark_median == 90
    assert isinstance(build_lighting("x", {"method": "none"}), LightingStage)


# ── The crop recognition reads ─────────────────────────────────────────────────────────────


def test_face_crop_prefers_the_corrected_image():
    original = face(130)[:, :, ::-1].copy()  # a normally lit BGR crop
    ctx = make_ctx(original)
    assert face_crop(ctx) is original
    fixed = np.full((112, 112, 3), 99, np.uint8)
    ctx.results["lighting"] = type("R", (), {"image": fixed})()
    assert face_crop(ctx) is fixed
    out = LightingStage(method="gamma").run(make_ctx(original))
    ctx.results["lighting"] = out.result  # nothing applied -> falls back to the aligned crop
    assert out.result.image is None and face_crop(ctx) is original
    assert face_crop(make_ctx(None)) is None


def test_recognition_embeds_the_corrected_crop():
    from faceguard.stages.recognition import RecognitionStage

    seen = []

    def embedder(batch):
        seen.append(batch.copy())
        return np.ones((len(batch), 4), np.float32)

    stage = RecognitionStage(model="r1", embedder=embedder)
    original = np.full((112, 112, 3), 10, np.uint8)
    ctx = make_ctx(original)
    stage.run(ctx)
    fixed = np.full((112, 112, 3), 99, np.uint8)
    ctx.results["lighting"] = type("R", (), {"image": fixed})()
    stage.run(ctx)
    assert seen[0].mean() == 10 and seen[1].mean() == 99
