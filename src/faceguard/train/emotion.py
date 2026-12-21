"""Training the emotion model on FER2013 pixels with the FER+ crowd-sourced labels.

FER2013 gives 35,887 48 x 48 grayscale faces whose original labels are noisy. FER+ (Barsoum et
al., Microsoft, 2016) re-labelled every image with about ten crowd workers: for each face we get the
number of votes per emotion. We use those votes as a *soft target* (a face that 6 people call
"happy" and 4 call "neutral" is 60 % happy and 40 % neutral), which teaches the model that some
faces are ambiguous, and score it against the *majority* vote.

Files (both are needed):

* ``fer2013.csv``     columns ``emotion, pixels, Usage``; ``pixels`` is 2304 numbers, space apart;
* ``fer2013new.csv``  the FER+ labels: ``Usage, Image name, neutral, happiness, surprise, sadness,
  anger, disgust, fear, contempt, unknown, NF``. Row *i* of this file labels row *i* of the other.

Images whose majority vote is "unknown", "NF" (not a face) or "contempt" are left out, as in the
FER+ paper. Training uses the ``Training`` rows, model choice the ``PublicTest`` rows, and the final
number comes from ``PrivateTest``, which is touched once.
"""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from faceguard.emotion import EMOTIONS, SIZE
from faceguard.models.emotion import EmotionNet

# FER+ column -> index in EMOTIONS
_COLUMNS = {
    "anger": EMOTIONS.index("angry"),
    "disgust": EMOTIONS.index("disgust"),
    "fear": EMOTIONS.index("fear"),
    "happiness": EMOTIONS.index("happy"),
    "sadness": EMOTIONS.index("sad"),
    "surprise": EMOTIONS.index("surprise"),
    "neutral": EMOTIONS.index("neutral"),
}
_OTHER = ("contempt", "unknown", "NF")
SPLITS = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}


class EmotionDataError(RuntimeError):
    """The FER files are missing, do not match, or have an unexpected format."""


@dataclass(slots=True)
class FerSplit:
    images: np.ndarray  # (N, 48, 48) uint8
    votes: np.ndarray  # (N, 7) float32, votes per emotion in the order of EMOTIONS
    soft: np.ndarray  # votes / sum of votes
    labels: np.ndarray  # (N,) majority class


def load_fer_plus(fer_csv: str | Path, labels_csv: str | Path) -> dict[str, FerSplit]:
    """Read both files and return the ``train``, ``val`` and ``test`` splits."""
    fer_csv, labels_csv = Path(fer_csv), Path(labels_csv)
    for path in (fer_csv, labels_csv):
        if not path.is_file():
            raise EmotionDataError(f"file not found: {path}")
    pixels: list[np.ndarray] = []
    usage: list[str] = []
    with fer_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"pixels", "Usage"} <= set(reader.fieldnames or []):
            raise EmotionDataError(f"{fer_csv.name} must have the columns pixels and Usage")
        for row in reader:
            values = np.asarray(row["pixels"].split(), dtype=np.uint8)
            if values.size != SIZE * SIZE:
                raise EmotionDataError(f"a face in {fer_csv.name} has {values.size} pixels")
            pixels.append(values.reshape(SIZE, SIZE))
            usage.append(row["Usage"])
    votes_rows: list[list[float]] = []
    other_rows: list[list[float]] = []
    label_usage: list[str] = []
    with labels_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        needed = set(_COLUMNS) | set(_OTHER) | {"Usage"}
        if not needed <= set(reader.fieldnames or []):
            raise EmotionDataError(
                f"{labels_csv.name} lacks columns: {sorted(needed - set(reader.fieldnames or []))}"
            )
        for row in reader:
            votes = np.zeros(len(EMOTIONS), dtype=np.float32)
            for column, index in _COLUMNS.items():
                votes[index] = float(row[column])
            votes_rows.append(votes.tolist())
            other_rows.append([float(row[c]) for c in _OTHER])
            label_usage.append(row["Usage"])
    if len(pixels) != len(votes_rows):
        raise EmotionDataError(
            f"{fer_csv.name} has {len(pixels)} faces but {labels_csv.name} has {len(votes_rows)}"
        )
    if usage != label_usage:
        raise EmotionDataError("the two files disagree on which rows are Training / Test")

    images = np.stack(pixels)
    votes = np.asarray(votes_rows, dtype=np.float32)
    other = np.asarray(other_rows, dtype=np.float32)
    kept_total = votes.sum(axis=1)
    majority = votes.argmax(axis=1)
    # Keep a face only if some real emotion has more votes than contempt, unknown or NF.
    keep = (kept_total > 0) & (votes.max(axis=1) > other.max(axis=1))
    usage_array = np.asarray(usage)
    out: dict[str, FerSplit] = {}
    for name, split in SPLITS.items():
        index = np.nonzero(keep & (usage_array == name))[0]
        v = votes[index]
        out[split] = FerSplit(
            images=images[index],
            votes=v,
            soft=v / v.sum(axis=1, keepdims=True),
            labels=majority[index],
        )
    return out


@dataclass(frozen=True, slots=True)
class EmotionTrainConfig:
    epochs: int = 60
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 5e-4
    width: int = 32
    dropout: float = 0.3
    seed: int = 0
    warmup_epochs: int = 3

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")


def augment(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random flip, small shift, zoom and rotation, brightness and contrast on (N, 1, H, W)."""
    n, device = x.shape[0], x.device

    def uniform(low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(n, generator=generator, device=device)

    flip = torch.rand(n, generator=generator, device=device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    angle = torch.deg2rad(uniform(-12, 12))
    scale = uniform(0.9, 1.1)
    shift = torch.stack([uniform(-0.08, 0.08), uniform(-0.08, 0.08)], dim=1)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack(
        [torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    contrast = uniform(0.7, 1.3).view(-1, 1, 1, 1)
    brightness = uniform(-0.2, 0.2).view(-1, 1, 1, 1)
    return (x * contrast + brightness).clamp(-1, 1)


def to_tensor(images: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(images).to(device).float().div(127.5).sub(1.0).unsqueeze(1)


@torch.no_grad()
def evaluate(model: EmotionNet, split: FerSplit, device: str, batch_size: int = 512) -> dict:
    """Accuracy against the majority vote, macro-F1, and the confusion matrix."""
    model.eval()
    predictions = []
    for start in range(0, len(split.images), batch_size):
        batch = to_tensor(split.images[start : start + batch_size], device)
        logits = model(batch) + model(batch.flip(3))  # mirrored copy averaged in: steadier
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    predicted = np.concatenate(predictions)
    classes = len(EMOTIONS)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (split.labels, predicted), 1)
    tp = np.diag(confusion).astype(float)
    precision = tp / np.maximum(confusion.sum(axis=0), 1)
    recall = tp / np.maximum(confusion.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    present = confusion.sum(axis=1) > 0
    return {
        "accuracy": float((predicted == split.labels).mean()),
        "macro_f1": float(f1[present].mean()),
        "per_class_recall": {e: float(r) for e, r in zip(EMOTIONS, recall, strict=True)},
        "confusion": confusion.tolist(),
        "n": int(len(split.labels)),
    }


def train_emotion(
    splits: dict[str, FerSplit],
    out_dir: str | Path,
    cfg: EmotionTrainConfig = EmotionTrainConfig(),
    device: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Train, keep the best epoch by validation accuracy, and score it once on the test split."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.seed)
    model = EmotionNet(cfg.width, dropout=cfg.dropout).to(device)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimiser = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0},
        ],
        lr=cfg.lr,
    )
    train = splits["train"]
    n = len(train.images)
    steps_per_epoch = max(1, n // cfg.batch_size)
    total = cfg.epochs * steps_per_epoch
    warmup = cfg.warmup_epochs * steps_per_epoch
    images = torch.from_numpy(train.images).to(device)
    soft = torch.from_numpy(train.soft).to(device)
    history, best_val, best_state, step = [], -1.0, None, 0
    started = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = torch.randperm(n, generator=generator, device=device)
        running = 0.0
        for i in range(steps_per_epoch):
            lr = cfg.lr * (
                (step + 1) / warmup
                if step < warmup
                else 0.5 * (1 + np.cos(np.pi * (step - warmup) / max(1, total - warmup)))
            )
            for group in optimiser.param_groups:
                group["lr"] = lr
            index = order[i * cfg.batch_size : (i + 1) * cfg.batch_size]
            x = images[index].float().div(127.5).sub(1.0).unsqueeze(1)
            logits = model(augment(x, generator))
            loss = -(soft[index] * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            running += float(loss.detach())
            step += 1
        val = evaluate(model, splits["val"], device)
        history.append(
            {"epoch": epoch, "loss": running / steps_per_epoch, "val_accuracy": val["accuracy"]}
        )
        if log:
            row = history[-1]
            log(f"epoch {epoch}/{cfg.epochs} loss {row['loss']:.4f} val {val['accuracy']:.4f}")
        if val["accuracy"] > best_val:
            best_val = val["accuracy"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    test = evaluate(model, splits["test"], device)
    val = evaluate(model, splits["val"], device)
    torch.save({"model": best_state, "config": asdict(cfg)}, out_dir / "best.pt")
    summary = {
        "val": val,
        "test": test,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_images": n,
        "seconds": time.time() - started,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def export_emotion_onnx(checkpoint: str | Path, out_path: str | Path) -> Path:
    """Write ``emotion.onnx`` ((N, 1, 48, 48) in [-1, 1] -> (N, 7) logits) and check it."""
    import onnx  # noqa: F401
    import onnxruntime as ort

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    model = EmotionNet(cfg["width"], dropout=cfg["dropout"])
    model.load_state_dict(state["model"])
    model.eval()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        torch.rand(1, 1, SIZE, SIZE),
        str(out_path),
        input_names=["face"],
        output_names=["logits"],
        dynamic_axes={"face": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    probe = torch.rand(4, 1, SIZE, SIZE) * 2 - 1
    with torch.no_grad():
        expected = model(probe).numpy()
    got = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"]).run(
        None, {"face": probe.numpy()}
    )[0]
    diff = float(np.abs(got - expected).max())
    if diff > 1e-4:
        out_path.unlink(missing_ok=True)
        raise RuntimeError(f"the ONNX file differs from the model by {diff:.2e}; export refused")
    return out_path
