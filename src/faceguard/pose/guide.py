"""Which pose is this? Used to guide enrolment and to decide what a frame is good for.

Enrolling five poses (front, left, right, up, down) gives the gallery a few views of each person,
which makes the match more robust to a turned head. A pose counts as a view when the angle passes
a threshold; between the thresholds it is "none" and the user is told to keep turning.
"""

from __future__ import annotations

from dataclasses import dataclass

POSE_BINS = ("front", "left", "right", "up", "down")

INSTRUCTIONS = {
    "front": "Look straight at the camera",
    "left": "Turn your head to your left",
    "right": "Turn your head to your right",
    "up": "Tilt your head up",
    "down": "Tilt your head down",
}


@dataclass(frozen=True, slots=True)
class PoseThresholds:
    """Angles in degrees.

    ``front_*`` is how far from straight a head may be and still count as "front". ``turn`` and
    ``tilt`` are how far it must turn (yaw) or tilt (pitch) to count as a side or up/down view.
    The defaults are the ones of the original project.
    """

    front_yaw: float = 20.0
    front_pitch: float = 15.0
    turn: float = 20.0
    tilt: float = 15.0
    max_roll: float = 30.0


def classify_pose(
    yaw: float, pitch: float, roll: float = 0.0, thresholds: PoseThresholds = PoseThresholds()
) -> str | None:
    """One of ``POSE_BINS``, or None when the head is between two views or tilted sideways.

    Yaw and pitch follow the conventions of :mod:`faceguard.pose.estimate`: positive yaw is the
    person's own left, positive pitch is looking up.
    """
    if abs(roll) > thresholds.max_roll:
        return None
    if abs(yaw) < thresholds.front_yaw and abs(pitch) < thresholds.front_pitch:
        return "front"
    # Pick the larger of the two turns so a diagonal pose is not counted twice.
    yaw_excess = abs(yaw) - thresholds.turn
    pitch_excess = abs(pitch) - thresholds.tilt
    if yaw_excess >= 0 and yaw_excess >= pitch_excess:
        return "left" if yaw > 0 else "right"
    if pitch_excess >= 0:
        return "up" if pitch > 0 else "down"
    return None


def instruction_for(pose_bin: str) -> str:
    try:
        return INSTRUCTIONS[pose_bin]
    except KeyError:
        raise ValueError(f"unknown pose {pose_bin!r}; choose one of {POSE_BINS}") from None
