"""Crop, distance gate and smoother: the liveness logic that needs no model."""

from __future__ import annotations

import numpy as np
import pytest

from faceguard.liveness import (
    INPUT_SIZE,
    CropSettings,
    GateStatus,
    LivenessSmoother,
    State,
    crop_face,
    face_size_status,
    preprocess,
)

# ---- crop --------------------------------------------------------------------------------------


def _frame(h: int = 480, w: int = 640) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_crop_uses_the_calibrated_region_for_a_known_box() -> None:
    # Box [250, 156, 159, 159] is a real detector result. By hand:
    #   centre x = 250 + 79.5 - 0.03 * 159 = 324.73, width  = 159 * 0.88 = 139.92 -> x 255..395
    #   centre y = 156 + 79.5 - 0.13 * 159 = 214.83, height = 159 * 1.33 = 211.47 -> y 109..321
    image = _frame()
    crop = crop_face(image, [250, 156, 159, 159])
    assert crop is not None and crop.shape == (212, 140, 3)
    assert np.array_equal(crop, image[109:321, 255:395])


def test_crop_is_clipped_to_the_frame_and_never_padded() -> None:
    image = _frame()
    # Box in the top-left corner. By hand: centre (47, 37), half sizes (44, 66.5), so the region
    # is x 3..91 and y -30..104. Only the top is outside the frame; it is cut at 0, not padded.
    crop = crop_face(image, [0, 0, 100, 100])
    assert crop is not None and crop.shape == (104, 88, 3)
    assert np.array_equal(crop, image[0:104, 3:91])
    # Box in the bottom-right corner: clipped at the right and bottom edges.
    corner = crop_face(image, [600, 440, 100, 100])
    assert corner is not None
    assert corner.shape[0] < 133 and corner.shape[1] < 88  # smaller than the full 133 x 88


@pytest.mark.parametrize(
    "box", [None, [10, 10, 0, 50], [10, 10, 50, -1], [700, 10, 50, 50], [10, 600, 50, 50]]
)
def test_crop_returns_none_for_unusable_boxes(box) -> None:
    assert crop_face(_frame(), box) is None


def test_crop_settings_are_validated_and_can_be_changed() -> None:
    with pytest.raises(ValueError):
        CropSettings(scale_w=0)
    plain = CropSettings(scale_w=1.0, scale_h=1.0, shift_x=0, shift_y=0)
    wide = crop_face(_frame(), [250, 156, 159, 159], plain)
    assert wide is not None and wide.shape == (159, 159, 3)


def test_preprocess_gives_rgb_in_minus_one_to_one() -> None:
    face = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    face[...] = (0, 128, 255)  # BGR: no blue, half green, full red
    out = preprocess(face)
    assert out.shape == (1, 3, INPUT_SIZE, INPUT_SIZE) and out.dtype == np.float32
    assert np.allclose(out[0, 0], 1.0)  # channel 0 is RED after the BGR -> RGB swap
    assert np.allclose(out[0, 1], (128 / 255 - 0.5) / 0.5, atol=1e-6)
    assert np.allclose(out[0, 2], -1.0)  # channel 2 is BLUE


def test_preprocess_resizes_other_sizes_to_80() -> None:
    pytest.importorskip("cv2")
    big = np.full((212, 140, 3), 90, dtype=np.uint8)
    out = preprocess(big)
    assert out.shape == (1, 3, 80, 80)
    assert np.allclose(out, (90 / 255 - 0.5) / 0.5, atol=1e-6)
    with pytest.raises(ValueError):
        preprocess(np.zeros((0, 0, 3), dtype=np.uint8))


# ---- gate --------------------------------------------------------------------------------------


def test_gate_boundaries() -> None:
    args = (640, 0.20, 0.70)  # min width 128, max width 448
    assert face_size_status([100, 100, 120, 120], *args) is GateStatus.TOO_FAR
    assert face_size_status([100, 100, 128, 128], *args) is GateStatus.OK
    assert face_size_status([100, 100, 250, 250], *args) is GateStatus.OK
    assert face_size_status([100, 100, 448, 448], *args) is GateStatus.OK
    assert face_size_status([100, 100, 480, 480], *args) is GateStatus.TOO_CLOSE
    assert face_size_status(None, *args) is GateStatus.TOO_FAR
    assert face_size_status([0, 0, 0, 0], *args) is GateStatus.TOO_FAR
    assert face_size_status([1, 2, 300, 300], 0, 0.2, 0.7) is GateStatus.TOO_FAR


# ---- smoother ----------------------------------------------------------------------------------


def test_smoother_rejects_bad_settings() -> None:
    with pytest.raises(ValueError):
        LivenessSmoother(t_on=0.10, t_off=0.30)
    with pytest.raises(ValueError):
        LivenessSmoother(window_s=0)
    with pytest.raises(ValueError):
        LivenessSmoother(min_frames=0)


def test_smoother_waits_for_min_frames_then_decides() -> None:
    s = LivenessSmoother(min_frames=3)
    assert s.update(0.0, 0.9)[0] == State.CHECKING
    assert s.update(0.1, 0.9)[0] == State.CHECKING
    state, mean = s.update(0.2, 0.9)
    assert state == State.REAL and mean == pytest.approx(0.9)


def test_smoother_hysteresis_keeps_state_between_the_two_thresholds() -> None:
    s = LivenessSmoother(window_s=1.0, t_on=0.30, t_off=0.10, min_frames=3)
    for t in (0.0, 0.2, 0.4):
        s.update(t, 0.9)
    assert s.state == State.REAL
    # The mean hovers around 0.20, between t_off and t_on: a Real state stays Real.
    for t, p in ((0.6, 0.20), (0.8, 0.18), (1.0, 0.22), (1.2, 0.15)):
        assert s.update(t, p)[0] == State.REAL
    # Once the old high scores leave the window and the mean falls below t_off: Fake.
    for t in (1.5, 1.8, 2.1):
        s.update(t, 0.05)
    assert s.state == State.FAKE
    # A Fake state needs the mean to reach t_on again; 0.22 is not enough.
    for t in (2.4, 2.7, 3.0):
        s.update(t, 0.22)
    assert s.state == State.FAKE
    for t in (3.3, 3.6, 3.9):
        s.update(t, 0.9)
    assert s.state == State.REAL


def test_smoother_resets_after_the_face_is_gone_too_long() -> None:
    s = LivenessSmoother(window_s=1.0, t_on=0.30, t_off=0.10, reset_s=1.0, min_frames=3)
    for t in (0.0, 0.2, 0.4):
        s.update(t, 0.9)
    assert s.update(0.9, None)[0] in (State.REAL, State.CHECKING)  # short gap: tolerated
    state, mean = s.update(2.0, None)  # 1.6 s since the last face
    assert state == State.CHECKING and mean is None
    assert s.update(2.1, 0.9)[0] == State.CHECKING  # starts over


def test_smoother_resets_when_the_face_jumps() -> None:
    s = LivenessSmoother(window_s=1.0, t_on=0.30, t_off=0.10, min_frames=3, jump_ratio=0.5)
    s.update(0.0, 0.9, [100, 100, 60, 60])
    s.update(0.2, 0.9, [102, 100, 60, 60])
    assert s.update(0.4, 0.9, [101, 101, 60, 60])[0] == State.REAL
    # The centre moves 200 px, far more than half the face width (30 px).
    assert s.update(0.6, 0.9, [300, 100, 60, 60])[0] == State.CHECKING
    assert len(s.history) == 1


def test_smoother_gives_the_same_answer_at_5_and_10_fps() -> None:
    slow = LivenessSmoother(window_s=1.0, t_on=0.30, t_off=0.10, min_frames=3)
    fast = LivenessSmoother(window_s=1.0, t_on=0.30, t_off=0.10, min_frames=3)
    for i in range(7):
        slow.update(i * 0.2, 0.85)
    for i in range(13):
        fast.update(i * 0.1, 0.85)
    assert slow.state == fast.state == State.REAL
    for i in range(7, 14):
        slow.update(i * 0.2, 0.02)
    for i in range(13, 26):
        fast.update(i * 0.1, 0.02)
    assert slow.state == fast.state == State.FAKE


def test_smoother_reset_clears_everything() -> None:
    s = LivenessSmoother(min_frames=1)
    s.update(0.0, 0.9, [1, 2, 3, 4])
    s.reset()
    assert s.state == State.CHECKING and not s.history and s.last_box is None
    assert s.last_face_t is None


def test_states_compare_equal_to_their_names() -> None:
    assert State.REAL == "Real" and State.FAKE == "Fake" and State.CHECKING == "Checking"
