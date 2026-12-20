"""Model files that are downloaded, never committed: where they come from and how they are checked.

Every file is pinned by size and SHA-256. A file that differs from the pinned version is refused,
so a corrupted download or a silently changed upstream file cannot change results unnoticed.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile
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
    # Some files are only published inside an archive. Then ``url`` is the archive, ``member`` the
    # file inside it, and the archive is pinned as well as the file.
    member: str | None = None
    archive_sha256: str | None = None
    archive_size: int | None = None
    # Optional files are not fetched by a plain `faceguard setup` (non-commercial reference models).
    optional: bool = False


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


_INSIGHTFACE = "https://github.com/deepinsight/insightface/releases/download/v0.7"

OPTIONAL_ASSETS: tuple[Asset, ...] = (
    Asset(
        name="p1_buffalo_l.onnx",
        url=f"{_INSIGHTFACE}/buffalo_l.zip",
        sha256="4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
        size=174_383_860,
        license="non-commercial research use (InsightFace pretrained models)",
        purpose="P1: pretrained ArcFace ResNet-50 recognizer, a reference to compare ours with",
        member="w600k_r50.onnx",
        archive_sha256="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
        archive_size=288_621_354,
        optional=True,
    ),
)


def models_dir(override: str | Path | None = None) -> Path:
    """Folder that holds the model files: argument, else $FACEGUARD_MODELS_DIR, else ./models."""
    if override is not None:
        return Path(override)
    env = os.environ.get(MODELS_DIR_ENV)
    return Path(env) if env else Path("models")


def get_asset(name: str) -> Asset:
    for asset in ASSETS + OPTIONAL_ASSETS:
        if asset.name == name:
            return asset
    known = ", ".join(a.name for a in ASSETS + OPTIONAL_ASSETS)
    raise KeyError(f"unknown model file {name!r}; known: {known}")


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


def _fetch(url: str, dest: Path, size: int, sha256: str, label: str) -> None:
    """Stream ``url`` into ``dest`` and check its size and hash. Leaves ``dest`` only if correct."""
    digest = hashlib.sha256()
    total = 0
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "faceguard-setup"})
        with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as out:
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                total += len(chunk)
    except OSError as exc:
        dest.unlink(missing_ok=True)
        raise AssetError(f"{label}: download failed: {exc}") from exc
    if total != size:
        dest.unlink(missing_ok=True)
        raise AssetError(f"{label}: expected {size} bytes, received {total}")
    if digest.hexdigest() != sha256:
        dest.unlink(missing_ok=True)
        raise AssetError(f"{label}: SHA-256 does not match the pinned value")


def _extract_member(archive: Path, member: str, dest: Path, asset: Asset) -> None:
    """Copy one named file out of a zip archive (nothing else is extracted) and verify it."""
    digest = hashlib.sha256()
    total = 0
    try:
        with zipfile.ZipFile(archive) as bundle, bundle.open(member) as src, dest.open("wb") as out:
            while chunk := src.read(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                total += len(chunk)
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        dest.unlink(missing_ok=True)
        raise AssetError(f"{asset.name}: cannot read {member!r} from the archive: {exc}") from exc
    if total != asset.size or digest.hexdigest() != asset.sha256:
        dest.unlink(missing_ok=True)
        raise AssetError(
            f"{asset.name}: the file inside the archive does not match the pinned value"
        )


def download(asset: Asset, directory: str | Path) -> Path:
    """Fetch one file into `directory`, verify it, and move it into place only if it is correct."""
    if urlparse(asset.url).scheme not in _ALLOWED_SCHEMES:
        raise AssetError(f"{asset.name}: only https downloads are allowed, got {asset.url!r}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / asset.name
    part = final.with_name(final.name + ".part")
    archive = final.with_name(final.name + ".archive.part")
    try:
        if asset.member is None:
            _fetch(asset.url, part, asset.size, asset.sha256, asset.name)
        else:
            if asset.archive_size is None or asset.archive_sha256 is None:
                raise AssetError(f"{asset.name}: an archive asset must pin the archive too")
            _fetch(asset.url, archive, asset.archive_size, asset.archive_sha256, asset.name)
            _extract_member(archive, asset.member, part, asset)
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)
        archive.unlink(missing_ok=True)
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
