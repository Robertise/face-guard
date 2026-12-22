"""Concrete stages (front-end, liveness, head pose, lighting, emotion, recognition).

Importing this package registers every stage type with `faceguard.core.REGISTRY`. The modules
import their heavy dependencies (MediaPipe, ONNX Runtime) only when a stage is built, so this
import stays cheap.
"""

from faceguard.stages import emotion, frontend, headpose, lighting, liveness, recognition

__all__ = ["emotion", "frontend", "headpose", "lighting", "liveness", "recognition"]
