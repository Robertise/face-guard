"""The training loop for a face-embedding model.

One run = one backbone + one margin head + one decoded training set. The loop is written so a run
can be stopped at any time and resumed: the data order and augmentation of an epoch depend only on
``(seed, epoch)``, and the checkpoint holds the model, head, optimiser and the epoch counter.

After every epoch the model is scored on the benchmark files that are present (LFW, CFP-FP,
AgeDB-30); the checkpoint with the best mean accuracy is kept as ``best.pt``.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from faceguard.eval import benchmarks as bm
from faceguard.models.backbones import EMBED_DIM, build_backbone, count_parameters
from faceguard.models.heads import build_head
from faceguard.train.augment import AugmentConfig, augment
from faceguard.train.data import BatchLoader, FaceArrays


@dataclass(slots=True)
class TrainConfig:
    data_dir: str = "data/train_arrays"
    out_dir: str = "checkpoints/recognition/run"
    bench_dir: str | None = "data/benchmarks"
    backbone: str = "ir50"
    head: str = "adaface"  # or "arcface"
    epochs: int = 30
    batch_size: int = 256
    lr: float = 0.1  # for batch 512; scaled linearly with the real batch size
    momentum: float = 0.9
    weight_decay: float = 5e-4
    warmup_epochs: float = 1.0
    scale: float = 64.0
    margin: float = 0.4
    h: float = 0.333  # AdaFace only
    seed: int = 0
    amp: str = "auto"  # "auto" (bf16 on a GPU that has it), "bf16", "fp16", "off"
    log_every: int = 100
    max_steps: int | None = None  # stop after this many steps in total (smoke tests)
    resume: bool = True
    augment: AugmentConfig = field(default_factory=AugmentConfig)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast_dtype(mode: str, device: torch.device) -> torch.dtype | None:
    if mode == "off" or device.type != "cuda":
        return None
    if mode == "fp16":
        return torch.float16
    if mode == "bf16" or (mode == "auto" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float16


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    """Linear warm-up, then cosine decay to zero."""
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def param_groups(modules: list[nn.Module], weight_decay: float) -> list[dict]:
    """Weight decay on matrices and kernels only, not on norm scales, biases or PReLU slopes."""
    decay, no_decay = [], []
    for module in modules:
        for p in module.parameters():
            if p.requires_grad:
                (decay if p.ndim >= 2 else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class TorchEmbedder:
    """Wraps a backbone as an embedder (uint8 RGB crops in, unit vectors out)."""

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self.model, self.device = model, device

    @torch.no_grad()
    def __call__(self, images_rgb: np.ndarray) -> np.ndarray:
        was_training = self.model.training
        self.model.eval()
        x = torch.from_numpy(np.ascontiguousarray(images_rgb)).to(self.device)
        x = x.permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
        out = self.model(x).float()
        self.model.train(was_training)
        return torch.nn.functional.normalize(out, dim=1).cpu().numpy()


def evaluate(model: nn.Module, device: torch.device, benches: list[bm.Benchmark]) -> dict:
    embedder = TorchEmbedder(model, device)
    return {b.name: bm.score_benchmark(embedder, b) for b in benches}


def mean_accuracy(scores: dict) -> float:
    return float(np.mean([s["accuracy"] for s in scores.values()])) if scores else float("nan")


def save_checkpoint(path: Path, **state) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # a crash during the write never leaves a half-written checkpoint


def train(
    cfg: TrainConfig,
    *,
    progress: Callable[[str], None] = print,
    benchmarks: list[bm.Benchmark] | None = None,
) -> dict:
    """Run (or resume) a training job. Returns the final summary, also saved as summary.json."""
    device = pick_device()
    arrays = FaceArrays(cfg.data_dir)  # fails first when the data is missing, creating nothing
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if benchmarks is None:
        files = bm.find_benchmarks(cfg.bench_dir) if cfg.bench_dir else []
        benchmarks = [bm.load_benchmark(f) for f in files]
    progress(
        f"{len(arrays)} images, {arrays.num_classes} identities, device {device.type}, "
        f"benchmarks: {[b.name for b in benchmarks] or 'none'}"
    )

    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # picks the fastest convolution for fixed shapes
        torch.set_float32_matmul_precision("high")
    model = build_backbone(cfg.backbone).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)  # faster convolutions on tensor cores
    head_kwargs = {"scale": cfg.scale, "margin": cfg.margin}
    if cfg.head == "adaface":
        head_kwargs["h"] = cfg.h
    head = build_head(cfg.head, EMBED_DIM, arrays.num_classes, **head_kwargs).to(device)
    base_lr = cfg.lr * cfg.batch_size / 512
    optimizer = torch.optim.SGD(
        param_groups([model, head], cfg.weight_decay), lr=base_lr, momentum=cfg.momentum
    )
    steps_per_epoch = len(arrays) // cfg.batch_size
    if steps_per_epoch < 1:
        raise ValueError("batch size is larger than the training set")
    total_steps = steps_per_epoch * cfg.epochs
    warmup = int(cfg.warmup_epochs * steps_per_epoch)
    dtype = autocast_dtype(cfg.amp, device)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    start_epoch, best = 0, -1.0
    last = out / "last.pt"
    if cfg.resume and last.is_file():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, best = state["epoch"] + 1, state["best"]
        progress(f"resumed from epoch {start_epoch}")

    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log_path = out / "train_log.csv"
    new_log = not log_path.exists() or start_epoch == 0
    log_file = log_path.open("w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["epoch", "step", "loss", "train_acc", "lr", "seconds"])

    loss_fn = nn.CrossEntropyLoss()
    scores: dict = {}
    t0 = time.time()
    model.train()
    head.train()
    done = False
    for epoch in range(start_epoch, cfg.epochs):
        generator = torch.Generator(device=device).manual_seed(cfg.seed * 100_003 + epoch)
        running, correct, seen = 0.0, 0, 0
        for i, (images, labels) in enumerate(BatchLoader(arrays, cfg.batch_size, cfg.seed, epoch)):
            step = epoch * steps_per_epoch + i
            lr = lr_at(step, total_steps, warmup, base_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x = augment(images.to(device, non_blocking=True), cfg.augment, generator)
            if device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                embedding = model(x)
            with torch.autocast(device.type, enabled=False):
                logits = head(embedding, labels)
                loss = loss_fn(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(labels)
            correct += int((logits.argmax(1) == labels).sum())
            seen += len(labels)
            if (i + 1) % cfg.log_every == 0:
                rate = (epoch - start_epoch) * steps_per_epoch + i + 1
                rate = rate * cfg.batch_size / max(time.time() - t0, 1e-9)
                progress(
                    f"epoch {epoch} step {i + 1}/{steps_per_epoch} loss {running / seen:.3f} "
                    f"lr {lr:.4f} {rate:.0f} img/s {time.time() - t0:.0f}s"
                )
            if cfg.max_steps is not None and step + 1 >= cfg.max_steps:
                done = True
                break
        log.writerow(
            [
                epoch,
                step + 1,
                f"{running / max(seen, 1):.5f}",
                f"{correct / max(seen, 1):.4f}",
                f"{lr:.6f}",
                f"{time.time() - t0:.0f}",
            ]
        )
        log_file.flush()
        scores = evaluate(model, device, benchmarks) if benchmarks else {}
        score = mean_accuracy(scores) if scores else -running / max(seen, 1)
        progress(
            f"epoch {epoch} done: loss {running / max(seen, 1):.3f} scores "
            f"{ {k: round(v['accuracy'], 4) for k, v in scores.items()} }"
        )
        state = {
            "model": model.state_dict(),
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best": max(best, score),
            "backbone": cfg.backbone,
            "embed_dim": EMBED_DIM,
            "scores": scores,
        }
        save_checkpoint(last, **state)
        if score > best:
            best = score
            save_checkpoint(out / "best.pt", **state)
        if done:
            break
    log_file.close()
    summary = {
        "backbone": cfg.backbone,
        "head": cfg.head,
        "parameters": count_parameters(model),
        "images": len(arrays),
        "identities": arrays.num_classes,
        "epochs_run": epoch + 1 if start_epoch < cfg.epochs else 0,
        "best_mean_accuracy": best if benchmarks else None,
        "last_scores": scores,
        "seconds": round(time.time() - t0),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
