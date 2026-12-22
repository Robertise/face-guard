"""Training data: a folder of face photos turned into one array that a GPU can be fed from.

Reading 490,000 small JPEG files every epoch keeps a rented GPU waiting on the CPU. Instead the
photos are decoded once into a single uint8 array on disk (``images.npy``, N x 112 x 112 x 3, about
18 GB for CASIA-WebFace) next to the integer label of every image (``labels.npy``). Training then
reads batches straight out of that file, which the operating system keeps in memory.

Folder layout expected by :func:`build_array`: one sub-folder per identity, photos inside.
"""

from __future__ import annotations

import hashlib
import json
import queue
import threading
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
SIZE = 112


class DataError(RuntimeError):
    """The training data is missing, empty or inconsistent."""


@dataclass(frozen=True, slots=True)
class ScanResult:
    paths: list[Path]
    labels: np.ndarray  # int32, one per path
    classes: list[str]  # folder names; label i is classes[i]


def scan_image_folder(root: str | Path, exclude: Iterable[str] = ()) -> ScanResult:
    """List every photo under ``root/<identity>/`` and number the identities from 0.

    Identities named in ``exclude`` are skipped (the overlap audit uses this to keep benchmark
    people out of training). Identities with no photo are skipped too. Order is sorted, so the
    same folder always gives the same numbering.
    """
    root = Path(root)
    if not root.is_dir():
        raise DataError(f"training folder not found: {root}")
    skip = set(exclude)
    paths: list[Path] = []
    labels: list[int] = []
    classes: list[str] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if folder.name in skip:
            continue
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            continue
        label = len(classes)
        classes.append(folder.name)
        paths.extend(files)
        labels.extend([label] * len(files))
    if not paths:
        raise DataError(f"no photos found under {root} (expected <identity>/<photo>.jpg)")
    return ScanResult(paths, np.asarray(labels, dtype=np.int32), classes)


def find_identity_root(path: str | Path, max_depth: int = 4) -> tuple[Path, int, int]:
    """Find the folder that holds one sub-folder of photos per person, below a downloaded dataset.

    Downloads often wrap the photos in extra folders (``archive/casia/<person>/<photo>``). This
    looks at most ``max_depth`` levels down and returns the folder with the most person folders,
    together with the number of person folders and of photos in them.
    """
    path = Path(path)
    if not path.is_dir():
        raise DataError(f"folder not found: {path}")
    best: tuple[Path, int, int] | None = None
    stack = [(path, 0)]
    while stack:
        folder, depth = stack.pop()
        subfolders = [p for p in folder.iterdir() if p.is_dir()]
        people = photos = 0
        for sub in subfolders:
            count = sum(1 for f in sub.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
            if count:
                people += 1
                photos += count
        if people and (best is None or people > best[1]):
            best = (folder, people, photos)
        if depth < max_depth:
            stack.extend((p, depth + 1) for p in subfolders)
    if best is None:
        raise DataError(f"no folder of photos found under {path} (looked {max_depth} levels down)")
    return best


def _read_rgb(path: Path, size: int) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise DataError(f"cannot read image: {path}")
    if image.shape[:2] != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def build_array(
    root: str | Path,
    out_dir: str | Path,
    *,
    size: int = SIZE,
    exclude: Iterable[str] = (),
    workers: int = 8,
    progress=None,
) -> dict:
    """Decode every photo once into ``out_dir/images.npy`` and write labels and a manifest."""
    scan = scan_image_folder(root, exclude)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(scan.paths)
    images = np.lib.format.open_memmap(
        out / "images.npy", mode="w+", dtype=np.uint8, shape=(n, size, size, 3)
    )
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for start in range(0, n, 4096):
            chunk = scan.paths[start : start + 4096]
            for i, array in enumerate(pool.map(lambda p: _read_rgb(p, size), chunk)):
                images[start + i] = array
            done += len(chunk)
            if progress:
                progress(f"decoded {done}/{n}")
    images.flush()
    del images
    np.save(out / "labels.npy", scan.labels)
    manifest = {
        "images": n,
        "identities": len(scan.classes),
        "size": size,
        "classes": scan.classes,
        "classes_sha256": hashlib.sha256("\n".join(scan.classes).encode()).hexdigest(),
        "source": str(root),
        "excluded": sorted(set(exclude)),
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
    return {k: v for k, v in manifest.items() if k != "classes"}


class FaceArrays:
    """The decoded training set, opened without loading it into memory."""

    def __init__(self, directory: str | Path) -> None:
        directory = Path(directory)
        try:
            self.images = np.load(directory / "images.npy", mmap_mode="r")
            self.labels = np.load(directory / "labels.npy")
            self.manifest = json.loads((directory / "manifest.json").read_text())
        except FileNotFoundError as exc:
            raise DataError(
                f"{directory} is not a decoded dataset ({exc.filename} missing); "
                "run `faceguard train prepare` first"
            ) from exc
        if len(self.images) != len(self.labels):
            raise DataError("images.npy and labels.npy have different lengths")
        self.num_classes = int(self.labels.max()) + 1

    def __len__(self) -> int:
        return len(self.labels)


class BatchLoader:
    """Yields ``(images uint8 (B, H, W, 3) tensor, labels int64 (B,) tensor)`` batches.

    The order of an epoch depends only on ``(seed, epoch)``, so a run that is stopped and resumed
    sees exactly the batches it would have seen. Batches are read in a background thread while the
    GPU works on the previous one. The last incomplete batch is dropped.
    """

    def __init__(
        self, arrays: FaceArrays, batch_size: int, seed: int, epoch: int, prefetch: int = 4
    ) -> None:
        self.arrays = arrays
        self.batch_size = batch_size
        order = np.random.default_rng([seed, epoch]).permutation(len(arrays))
        steps = len(order) // batch_size
        self._batches = [
            np.sort(order[i * batch_size : (i + 1) * batch_size]) for i in range(steps)
        ]  # sorted indices read the file in order, which is much faster than random order
        self.prefetch = prefetch

    def __len__(self) -> int:
        return len(self._batches)

    def __iter__(self) -> Iterator[tuple]:
        import torch

        q: queue.Queue = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()

        def produce() -> None:
            try:
                for index in self._batches:
                    if stop.is_set():
                        return
                    images = torch.from_numpy(np.ascontiguousarray(self.arrays.images[index]))
                    labels = torch.from_numpy(self.arrays.labels[index].astype(np.int64))
                    if pin:  # page-locked memory makes the copy to the GPU faster
                        images, labels = images.pin_memory(), labels.pin_memory()
                    q.put((images, labels))
            except BaseException as exc:  # noqa: BLE001 - handed to the consumer
                q.put(exc)
                return
            q.put(None)

        pin = torch.cuda.is_available()
        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            while not q.empty():  # let a blocked producer finish
                q.get_nowait()
