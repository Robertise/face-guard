"""Head pose stage: how far is the head turned, and is the face usable at that angle?

Reads the mesh from the front-end, estimates yaw, pitch and roll (see
:mod:`faceguard.pose.estimate` for the conventions), and names the pose (front, left, right, up,
down) used by guided enrolment. When the head is turned beyond the limits the stage stops the run:
recognition is unreliable on a face that is nearly in profile, and an honest "turn towards the
camera" is better than a wrong name.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from faceguard.core.registry import REGISTRY
from faceguard.core.stage import StageOutput
from faceguard.core.types import Context
from faceguard.pose import Pose, PoseError, PoseThresholds, classify_pose, estimate_pose


@dataclass(frozen=True, slots=True)
class HeadPoseResult:
    """``pose_bin`` is one of the five enrolment views, or None between two views."""

    pose: Pose
    pose_bin: str | None
    frontal: bool


class HeadPoseStage:
    """Pipeline stage ``headpose``."""

    def __init__(
        self,
        name: str = "headpose",
        *,
        max_yaw: float = 50.0,
        max_pitch: float = 40.0,
        max_roll: float = 45.0,
        max_error_px: float = 12.0,
        focal_scale: float = 1.0,
        thresholds: PoseThresholds | None = None,
    ) -> None:
        if min(max_yaw, max_pitch, max_roll) <= 0:
            raise ValueError("max_yaw, max_pitch and max_roll must be positive")
        if max_error_px <= 0 or focal_scale <= 0:
            raise ValueError("max_error_px and focal_scale must be positive")
        self.name = name
        self.max_yaw, self.max_pitch, self.max_roll = max_yaw, max_pitch, max_roll
        self.max_error_px = max_error_px
        self.focal_scale = focal_scale
        self.thresholds = thresholds or PoseThresholds()

    def run(self, ctx: Context) -> StageOutput:
        front = ctx.results.get("frontend")
        if front is None:
            raise RuntimeError("the headpose stage needs a `frontend` result: run frontend first")
        if front.mesh is None:
            return StageOutput(result=None, stop="no_landmarks")
        height, width = ctx.frame.image.shape[:2]
        try:
            pose = estimate_pose(front.mesh, width, height, focal_scale=self.focal_scale)
        except PoseError:
            return StageOutput(result=None, stop="pose_failed")
        pose_bin = classify_pose(pose.yaw, pose.pitch, pose.roll, self.thresholds)
        result = HeadPoseResult(pose=pose, pose_bin=pose_bin, frontal=pose_bin == "front")
        if pose.error_px > self.max_error_px:
            return StageOutput(result=result, stop="pose_unreliable")
        if (
            abs(pose.yaw) > self.max_yaw
            or abs(pose.pitch) > self.max_pitch
            or abs(pose.roll) > self.max_roll
        ):
            return StageOutput(result=result, stop="extreme_pose")
        return StageOutput(result=result)


@REGISTRY.register("headpose")
def build_headpose(name: str, params: Mapping[str, Any]) -> HeadPoseStage:
    params = dict(params)
    if "thresholds" in params:
        params["thresholds"] = PoseThresholds(**params["thresholds"])
    return HeadPoseStage(name, **params)
