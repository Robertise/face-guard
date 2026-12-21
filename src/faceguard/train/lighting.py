"""Training the exposure-fixing network without any "good" target image.

Zero-DCE needs no pairs of dark and bright photos. It learns from four rules about what a good
result looks like, which are written as losses (the weights follow the paper's defaults):

* **spatial consistency** (``spa``): the difference between neighbouring regions must stay the
  same as in the input, so edges and texture are kept and not smeared;
* **exposure control** (``exp``): small patches should have a mean brightness near a well-exposed
  level (0.6), so dark areas come up and blown-out areas come down;
* **colour constancy** (``col``): the average of the three colour channels should be alike, so no
  colour cast is added;
* **illumination smoothness** (``tv``): the curve map must change smoothly from pixel to pixel,
  so neighbouring pixels get similar adjustments.

Training images are normally lit aligned face crops. Each one is randomly made darker or brighter
(``degrade_torch``), the network is asked to fix it, and the four losses judge the result.
The original image is never used as a target.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from faceguard.lighting.degrade import degrade_torch
from faceguard.models.zerodce import CurveNet, count_parameters


@dataclass(frozen=True, slots=True)
class LightingTrainConfig:
    steps: int = 6000
    batch_size: int = 64
    lr: float = 1e-4
    seed: int = 0
    width: int = 32
    iterations: int = 8
    # Losses (the paper's defaults for Zero-DCE).
    w_spa: float = 1.0
    w_exp: float = 10.0
    w_col: float = 5.0
    w_tv: float = 200.0
    exposure_target: float = 0.6
    patch: int = 16
    # How the training images are made bad: a log-uniform gain between these, per image.
    dark_gain: tuple[float, float] = (0.03, 0.6)
    bright_gain: tuple[float, float] = (1.8, 10.0)
    p_dark: float = 0.5
    p_bright: float = 0.4  # the rest stay as they are

    def __post_init__(self) -> None:
        if self.steps < 1 or self.batch_size < 1:
            raise ValueError("steps and batch_size must be positive")
        if not self.p_dark >= 0 and not self.p_bright >= 0:
            raise ValueError("probabilities must not be negative")
        if self.p_dark + self.p_bright > 1.0:
            raise ValueError("p_dark + p_bright must not exceed 1")


# ── The four losses ─────────────────────────────────────────────────────────────────────────


def _gray(x: torch.Tensor) -> torch.Tensor:
    return x.mean(dim=1, keepdim=True)


def spatial_consistency_loss(enhanced: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    """Differences between a 4 x 4 region and its four neighbours must match those of the input."""
    e, o = F.avg_pool2d(_gray(enhanced), 4), F.avg_pool2d(_gray(original), 4)
    total = enhanced.new_zeros(())
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        e_neighbour = torch.roll(e, shifts=(dy, dx), dims=(2, 3))
        o_neighbour = torch.roll(o, shifts=(dy, dx), dims=(2, 3))
        diff = (e - e_neighbour).abs() - (o - o_neighbour).abs()
        # The roll wraps around the border; ignore the wrapped row or column.
        mask = torch.ones_like(diff)
        if dy == 1:
            mask[:, :, 0, :] = 0
        elif dy == -1:
            mask[:, :, -1, :] = 0
        if dx == 1:
            mask[:, :, :, 0] = 0
        elif dx == -1:
            mask[:, :, :, -1] = 0
        total = total + ((diff * mask) ** 2).sum() / mask.sum().clamp_min(1.0)
    return total


def exposure_loss(enhanced: torch.Tensor, target: float, patch: int) -> torch.Tensor:
    means = F.avg_pool2d(_gray(enhanced), patch)
    return ((means - target) ** 2).mean()


def color_constancy_loss(enhanced: torch.Tensor) -> torch.Tensor:
    r, g, b = enhanced.mean(dim=(2, 3)).unbind(dim=1)
    return ((r - g) ** 2 + (r - b) ** 2 + (g - b) ** 2).mean()


def smoothness_loss(a: torch.Tensor) -> torch.Tensor:
    dy = (a[:, :, 1:, :] - a[:, :, :-1, :]).pow(2).mean()
    dx = (a[:, :, :, 1:] - a[:, :, :, :-1]).pow(2).mean()
    return dy + dx


def total_loss(
    enhanced: torch.Tensor, a: torch.Tensor, original: torch.Tensor, cfg: LightingTrainConfig
) -> tuple[torch.Tensor, dict[str, float]]:
    parts = {
        "spa": spatial_consistency_loss(enhanced, original),
        "exp": exposure_loss(enhanced, cfg.exposure_target, cfg.patch),
        "col": color_constancy_loss(enhanced),
        "tv": smoothness_loss(a),
    }
    loss = (
        cfg.w_spa * parts["spa"]
        + cfg.w_exp * parts["exp"]
        + cfg.w_col * parts["col"]
        + cfg.w_tv * parts["tv"]
    )
    return loss, {k: float(v.detach()) for k, v in parts.items()}


def random_exposure(
    batch: torch.Tensor, cfg: LightingTrainConfig, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Darken, brighten or keep each image, with a gain drawn log-uniformly."""
    n, device = batch.shape[0], batch.device
    kind = torch.rand(n, generator=generator, device=device)
    u = torch.rand(n, generator=generator, device=device)
    lo_d, hi_d = (math.log(v) for v in cfg.dark_gain)
    lo_b, hi_b = (math.log(v) for v in cfg.bright_gain)
    gain = torch.ones(n, device=device)
    dark = kind < cfg.p_dark
    bright = (kind >= cfg.p_dark) & (kind < cfg.p_dark + cfg.p_bright)
    gain = torch.where(dark, torch.exp(lo_d + u * (hi_d - lo_d)), gain)
    gain = torch.where(bright, torch.exp(lo_b + u * (hi_b - lo_b)), gain)
    return degrade_torch(batch, gain, generator=generator, noise=True)


# ── Training ────────────────────────────────────────────────────────────────────────────────


def _batches(images: np.ndarray, batch_size: int, seed: int):
    """Endless random batches: uint8 (N, H, W, 3) crops as float tensors (N, 3, H, W) in [0, 1]."""
    rng = np.random.default_rng(seed)
    n = len(images)
    while True:
        index = np.sort(rng.choice(n, size=min(batch_size, n), replace=False))
        batch = torch.from_numpy(np.ascontiguousarray(images[index])).permute(0, 3, 1, 2)
        flip = torch.from_numpy(rng.random(len(index)) < 0.5)
        batch = torch.where(flip.view(-1, 1, 1, 1), batch.flip(3), batch)
        yield batch.float() / 255.0


def train_lighting(
    images: np.ndarray,
    out_dir: str | Path,
    cfg: LightingTrainConfig = LightingTrainConfig(),
    device: str | None = None,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Train on uint8 RGB crops (N, H, W, 3) and write ``last.pt`` and ``history.json``."""
    if images.ndim != 4 or images.shape[3] != 3 or images.dtype != np.uint8:
        raise ValueError(
            f"expected uint8 RGB crops (N, H, W, 3), got {images.dtype} {images.shape}"
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.seed)
    model = CurveNet(cfg.width, cfg.iterations).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    history = []
    started = time.time()
    batches = _batches(images, cfg.batch_size, cfg.seed)
    for step in range(1, cfg.steps + 1):
        clean = next(batches).to(device)
        bad = random_exposure(clean, cfg, generator)
        enhanced, a = model(bad)
        loss, parts = total_loss(enhanced, a, bad, cfg)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimiser.step()
        if step % 100 == 0 or step == cfg.steps:
            row = {
                "step": step,
                "loss": float(loss.detach()),
                **parts,
                "seconds": time.time() - started,
            }
            history.append(row)
            if log:
                log(
                    f"step {step}/{cfg.steps} loss {row['loss']:.4f} spa {parts['spa']:.4f} "
                    f"exp {parts['exp']:.4f} col {parts['col']:.4f} tv {parts['tv']:.5f}"
                )
    torch.save(
        {"model": model.state_dict(), "config": asdict(cfg), "parameters": count_parameters(model)},
        out_dir / "last.pt",
    )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return out_dir / "last.pt"


def export_lighting_onnx(checkpoint: str | Path, out_path: str | Path, size: int = 112) -> Path:
    """Write the enhancer as ONNX: RGB float [0, 1] (N, 3, H, W) -> enhanced image, same shape.

    The file is checked against the PyTorch model and removed when the two differ by more than 1e-4.
    """
    import onnx  # noqa: F401  (fail early with a clear message when it is missing)
    import onnxruntime as ort

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    model = CurveNet(cfg["width"], cfg["iterations"])
    model.load_state_dict(state["model"])
    model.eval()

    class ImageOnly(torch.nn.Module):
        def __init__(self, inner: CurveNet) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner(x)[0].clamp(0.0, 1.0)

    wrapped = ImageOnly(model).eval()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, size, size)
    torch.onnx.export(
        wrapped,
        dummy,
        str(out_path),
        input_names=["image"],
        output_names=["enhanced"],
        dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17,
        dynamo=False,
    )
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    probe = torch.rand(3, 3, size, size)
    with torch.no_grad():
        expected = wrapped(probe).numpy()
    got = session.run(None, {"image": probe.numpy()})[0]
    diff = float(np.abs(got - expected).max())
    if diff > 1e-4:
        out_path.unlink(missing_ok=True)
        raise RuntimeError(f"the ONNX file differs from the model by {diff:.2e}; export refused")
    return out_path
