"""Model files that are downloaded, never committed: where they come from and how they are checked.

Every file is pinned by size and SHA-256. A file that differs from the pinned version is refused,
so a corrupted download or a silently changed upstream file cannot change results unnoticed.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

MODELS_DIR_ENV = "FACEGUARD_MODELS_DIR"
_CHUNK = 1 << 16
# "file" exists only so tests can serve a local file instead of using the network.
_ALLOWED_SCHEMES = {"https", "file"}


class AssetError(RuntimeError):
    """A model file could not be fetched, or does not match its pinned size and hash."""


@dataclass(frozen=True, slots=True)
class Asset:
    name: str  # file name inside the models folder
    url: str
    sha256: str
    size: int  # bytes
    license: str
    purpose: str


_STORAGE = "https://storage.googleapis.com/mediapipe-models"

ASSETS: tuple[Asset, ...] = (
    Asset(
        name="blaze_face_short_range.tflite",
        url=f"{_STORAGE}/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        sha256="b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
        size=229_746,
        license="Apache-2.0",
        purpose="face box for the liveness crop",
    ),
    Asset(
        name="face_landmarker.task",
        url=f"{_STORAGE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        size=3_758_596,
        license="Apache-2.0",
        purpose="478 face landmarks for alignment and head pose",
    ),
)


def models_dir(override: str | Path | None = None) -> Path:
    """Folder that holds the model files: argument, else $FACEGUARD_MODELS_DIR, else ./models."""
    if override is not None:
        return Path(override)
    env = os.environ.get(MODELS_DIR_ENV)
    return Path(env) if env else Path("models")


def get_asset(name: str) -> Asset:
    for asset in ASSETS:
        if asset.name == name:
            return asset
    raise KeyError(f"unknown model file {name!r}; known: {', '.join(a.name for a in ASSETS)}")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def status(asset: Asset, directory: str | Path) -> str:
    """'ok', 'missing' or 'corrupt' (present but different from the pinned version)."""
    path = Path(directory) / asset.name
    if not path.is_file():
        return "missing"
    if path.stat().st_size != asset.size or sha256_file(path) != asset.sha256:
        return "corrupt"
    return "ok"


def download(asset: Asset, directory: str | Path) -> Path:
    """Fetch one file into `directory`, verify it, and move it into place only if it is correct."""
    if urlparse(asset.url).scheme not in _ALLOWED_SCHEMES:
        raise AssetError(f"{asset.name}: only https downloads are allowed, got {asset.url!r}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / asset.name
    part = final.with_name(final.name + ".part")
    digest = hashlib.sha256()
    total = 0
    try:
        request = urllib.request.Request(asset.url, headers={"User-Agent": "faceguard-setup"})
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                total += len(chunk)
        if total != asset.size:
            raise AssetError(f"{asset.name}: expected {asset.size} bytes, received {total}")
        if digest.hexdigest() != asset.sha256:
            raise AssetError(f"{asset.name}: SHA-256 does not match the pinned value")
        os.replace(part, final)
    except OSError as exc:
        raise AssetError(f"{asset.name}: download failed: {exc}") from exc
    finally:
        part.unlink(missing_ok=True)
    return final


def ensure(asset: Asset, directory: str | Path, *, force: bool = False) -> str:
    """Make sure the file is present and correct. Returns 'present' or 'downloaded'."""
    current = status(asset, directory)
    if current == "ok":
        return "present"
    if current == "corrupt" and not force:
        raise AssetError(
            f"{asset.name}: the file differs from the pinned version; "
            "run `faceguard setup --force` to replace it"
        )
    download(asset, directory)
    return "downloaded"


def require(name: str, directory: str | Path | None = None) -> Path:
    """Path of a verified model file, for stages to load. Raises with the fix in the message."""
    asset = get_asset(name)
    folder = models_dir(directory)
    state = status(asset, folder)
    if state == "missing":
        raise FileNotFoundError(f"{asset.name} not found in {folder}. Run `faceguard setup`.")
    if state == "corrupt":
        raise AssetError(
            f"{asset.name} in {folder} differs from the pinned version. "
            "Run `faceguard setup --force`."
        )
    return folder / asset.name
