"""Make a normally lit face look under- or over-exposed, the way a camera would.

Used to train the learned enhancer and to measure every method on the same, repeatable bad light.

Light is added up in a *linear* space, not in the gamma-encoded values of a photo file, so the
brightness is changed the way exposure changes it: the image is converted to linear light
(``x ** 2.2``), multiplied by an exposure ``gain`` (0.1 = a tenth of the light, 4 = four times),
noise is added (grainy when dark, because few photons arrive), values are cut at white, and the
result is encoded back and rounded to 8 bits.

``degrade`` works on numpy images (evaluation); ``degrade_torch`` does the same on a batch of
tensors on the GPU (training). A test keeps the two the same.
"""

from __future__ import annotations

import numpy as np

GAMMA = 2.2
SHOT_NOISE = 0.004  # noise variance that grows with the light (photon counting)
READ_NOISE = 0.002  # noise that does not depend on the light (sensor electronics)


def degrade(image: np.ndarray, gain: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """RGB uint8 -> RGB uint8 with the exposure multiplied by ``gain``. ``rng=None``: no noise."""
    if gain <= 0:
        raise ValueError("gain must be positive")
    linear = (image.astype(np.float32) / 255.0) ** GAMMA * gain
    if rng is not None:
        sigma = np.sqrt(SHOT_NOISE * linear + READ_NOISE**2)
        linear = linear + rng.standard_normal(linear.shape).astype(np.float32) * sigma
    encoded = np.clip(linear, 0.0, 1.0) ** (1.0 / GAMMA)
    return np.round(encoded * 255.0).astype(np.uint8)


def degrade_torch(x, gain, generator=None, noise: bool = True):
    """The same on a float tensor ``x`` (N, 3, H, W) in [0, 1] with a gain per image (N,)."""
    import torch

    linear = x.clamp(0, 1) ** GAMMA * gain.view(-1, 1, 1, 1)
    if noise:
        sigma = torch.sqrt(SHOT_NOISE * linear + READ_NOISE**2)
        eps = torch.randn(linear.shape, generator=generator, device=x.device, dtype=x.dtype)
        linear = linear + eps * sigma
    return linear.clamp(0, 1) ** (1.0 / GAMMA)


# The exposures used by the evaluation, as (name, gain). Gain 1 is "no change".
CONDITIONS = (
    ("dark_mild", 0.30),
    ("dark_strong", 0.12),
    ("dark_extreme", 0.05),
    ("bright_mild", 3.0),
    ("bright_strong", 8.0),
)
