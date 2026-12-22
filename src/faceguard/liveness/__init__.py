"""The pieces of the liveness check that need no neural network.

* :mod:`~faceguard.liveness.crop`: the calibrated face crop and the model's input format;
* :mod:`~faceguard.liveness.gate`: refuse faces that are too far from or too close to the camera;
* :mod:`~faceguard.liveness.smoother`: turn noisy per-frame scores into a stable Real/Fake state.

The stage that ties them to the model is :mod:`faceguard.stages.liveness`.
"""

from faceguard.liveness.crop import INPUT_SIZE, CropSettings, crop_face, preprocess
from faceguard.liveness.gate import GateStatus, face_size_status
from faceguard.liveness.smoother import LivenessSmoother, State

__all__ = [
    "INPUT_SIZE",
    "CropSettings",
    "GateStatus",
    "LivenessSmoother",
    "State",
    "crop_face",
    "face_size_status",
    "preprocess",
]
