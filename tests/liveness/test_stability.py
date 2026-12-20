# -*- coding: utf-8 -*-
"""
tests/liveness/test_stability.py
================================
Unit tests for FAS stability modules:
1. LivenessSmoother (hysteresis, drop-below t_off, timeout reset, jump reset, fps invariance, asserts)
2. face_size_status (boundary checks)
"""

import pytest
from liveness.temporal import LivenessSmoother
from liveness.gates import face_size_status


# ── 1. Smoother Tests ─────────────────────────────────────────────────────────

def test_smoother_assertion_invalid_thresholds():
    """Assert t_off <= t_on must raise AssertionError if violated."""
    with pytest.raises(AssertionError):
        LivenessSmoother(t_on=0.10, t_off=0.30)


def test_smoother_hysteresis():
    """Oscillating confidence between t_off and t_on must NOT flip state."""
    smoother = LivenessSmoother(window_s=1.0, t_on=0.30, t_off=0.10, min_frames=3)

    # 1. Start with high confidence -> transitions to 'Real'
    st, _ = smoother.update(0.0, 0.9)
    assert st == "Checking"
    st, _ = smoother.update(0.2, 0.9)
    assert st == "Checking"
    st, _ = smoother.update(0.4, 0.9)
    assert st == "Real"

    # 2. Confidence hovers around 0.20 (between t_off=0.10 and t_on=0.30)
    # Mean stays around 0.20. State should remain 'Real' (hysteresis!)
    st, m = smoother.update(0.6, 0.20)
    assert st == "Real"
    st, m = smoother.update(0.8, 0.18)
    assert st == "Real"
    st, m = smoother.update(1.0, 0.22)
    assert st == "Real"
    st, m = smoother.update(1.2, 0.15)
    assert st == "Real"

    # 3. Drops below t_off (0.10) after older values slide out of window_s (1.0s)
    smoother.update(1.5, 0.05)
    smoother.update(1.8, 0.05)
    st, m = smoother.update(2.1, 0.05)
    assert st == "Fake"

    # 4. Confidence rises back to 0.22 (between t_off=0.10 and t_on=0.30)
    # State should remain 'Fake' until mean >= 0.30
    smoother.update(2.4, 0.22)
    smoother.update(2.7, 0.22)
    st, m = smoother.update(3.0, 0.22)
    assert st == "Fake"


def test_smoother_face_absence_timeout_reset():
    """When face is absent (None) for > reset_s, smoother must reset to Checking."""
    smoother = LivenessSmoother(window_s=1.0, t_on=0.30, t_off=0.10, reset_s=1.0, min_frames=3)

    # Establish Real state
    smoother.update(0.0, 0.9)
    smoother.update(0.2, 0.9)
    st, _ = smoother.update(0.4, 0.9)
    assert st == "Real"

    # Face absent for 0.5s (<= reset_s)
    st, _ = smoother.update(0.9, None)
    # Still within window or in grace period
    assert st in ("Real", "Checking")

    # Face absent for > 1.0s (t=2.0, gap = 2.0 - 0.4 = 1.6s > reset_s)
    st, m = smoother.update(2.0, None)
    assert st == "Checking"
    assert m is None

    # Next detected face should start from Checking
    st, _ = smoother.update(2.1, 0.9)
    assert st == "Checking"


def test_smoother_bbox_spatial_jump_reset():
    """When face center jumps > jump_ratio * face_w, smoother must reset."""
    smoother = LivenessSmoother(window_s=1.0, t_on=0.30, t_off=0.10, min_frames=3, jump_ratio=0.5)

    # Initial stable face
    smoother.update(0.0, 0.9, bbox=[100, 100, 60, 60])
    smoother.update(0.2, 0.9, bbox=[102, 100, 60, 60])
    st, _ = smoother.update(0.4, 0.9, bbox=[101, 101, 60, 60])
    assert st == "Real"

    # Large sudden jump: center moves by 200px (jump > 0.5 * 60 = 30px)
    st, _ = smoother.update(0.6, 0.9, bbox=[300, 100, 60, 60])
    # Jump triggered reset, so with only 1 frame in history it must be Checking
    assert st == "Checking"


def test_smoother_fps_invariance():
    """5 fps and 10 fps streams observing the same signal reach matching states."""
    s_5fps = LivenessSmoother(window_s=1.0, t_on=0.30, t_off=0.10, min_frames=3)
    s_10fps = LivenessSmoother(window_s=1.0, t_on=0.30, t_off=0.10, min_frames=3)

    # Phase 1: High live signal for 1.2s
    for i in range(7):  # 0.0, 0.2, ..., 1.2
        t = i * 0.2
        s_5fps.update(t, 0.85)

    for i in range(13):  # 0.0, 0.1, ..., 1.2
        t = i * 0.1
        s_10fps.update(t, 0.85)

    # Both should be Real
    assert s_5fps.state == "Real"
    assert s_10fps.state == "Real"

    # Phase 2: Low signal for 1.2s
    for i in range(7, 14):
        t = i * 0.2
        s_5fps.update(t, 0.02)

    for i in range(13, 26):
        t = i * 0.1
        s_10fps.update(t, 0.02)

    # Both should be Fake
    assert s_5fps.state == "Fake"
    assert s_10fps.state == "Fake"


# ── 2. Gate Tests ─────────────────────────────────────────────────────────────

def test_face_size_status_boundaries():
    frame_w = 640
    min_r = 0.20  # min_w = 128
    max_r = 0.70  # max_w = 448

    # too far (< min_ratio)
    assert face_size_status([100, 100, 120, 120], frame_w, min_r, max_r) == "too_far"

    # exact boundary min_ratio
    assert face_size_status([100, 100, 128, 128], frame_w, min_r, max_r) == "ok"

    # comfortably in range
    assert face_size_status([100, 100, 250, 250], frame_w, min_r, max_r) == "ok"

    # exact boundary max_ratio
    assert face_size_status([100, 100, 448, 448], frame_w, min_r, max_r) == "ok"

    # too close (> max_ratio)
    assert face_size_status([100, 100, 480, 480], frame_w, min_r, max_r) == "too_close"

    # edge cases
    assert face_size_status(None, frame_w, min_r, max_r) == "too_far"
    assert face_size_status([0, 0, 0, 0], frame_w, min_r, max_r) == "too_far"
