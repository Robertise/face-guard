import dataclasses
import hashlib

import pytest

from faceguard import assets
from faceguard.assets import Asset, AssetError


def make_asset(tmp_path, name="model.bin", payload=b"abc" * 500):
    """A fake model file served from disk through a file:// URL, so no network is needed."""
    source = tmp_path / "server" / name
    source.parent.mkdir(exist_ok=True)
    source.write_bytes(payload)
    asset = Asset(
        name=name,
        url=source.as_uri(),
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        license="MIT",
        purpose="test",
    )
    return asset, source


def test_download_installs_a_verified_file(tmp_path):
    asset, _ = make_asset(tmp_path)
    target = tmp_path / "models"
    path = assets.download(asset, target)
    assert path == target / asset.name
    assert assets.status(asset, target) == "ok"
    assert not list(target.glob("*.part"))


def test_wrong_hash_is_rejected_and_nothing_is_left_behind(tmp_path):
    asset, _ = make_asset(tmp_path)
    bad = dataclasses.replace(asset, sha256="0" * 64)
    with pytest.raises(AssetError, match="SHA-256"):
        assets.download(bad, tmp_path / "models")
    assert list((tmp_path / "models").iterdir()) == []


def test_truncated_download_is_rejected(tmp_path):
    asset, _ = make_asset(tmp_path)
    bad = dataclasses.replace(asset, size=asset.size + 5)
    with pytest.raises(AssetError, match="expected"):
        assets.download(bad, tmp_path / "models")
    assert list((tmp_path / "models").iterdir()) == []


def test_missing_source_is_an_asset_error(tmp_path):
    asset, source = make_asset(tmp_path)
    source.unlink()
    with pytest.raises(AssetError, match="download failed"):
        assets.download(asset, tmp_path / "models")


def test_only_https_urls_are_downloaded(tmp_path):
    asset, _ = make_asset(tmp_path)
    plain = dataclasses.replace(asset, url="http://example.invalid/model.bin")
    with pytest.raises(AssetError, match="https"):
        assets.download(plain, tmp_path / "models")


def test_ensure_does_not_download_a_valid_file_again(tmp_path):
    asset, source = make_asset(tmp_path)
    target = tmp_path / "models"
    assert assets.ensure(asset, target) == "downloaded"
    source.unlink()  # a second download would now fail
    assert assets.ensure(asset, target) == "present"


def test_ensure_refuses_to_overwrite_a_changed_file_unless_forced(tmp_path):
    asset, _ = make_asset(tmp_path)
    target = tmp_path / "models"
    target.mkdir()
    (target / asset.name).write_bytes(b"something else")
    assert assets.status(asset, target) == "corrupt"
    with pytest.raises(AssetError, match="--force"):
        assets.ensure(asset, target)
    assert assets.ensure(asset, target, force=True) == "downloaded"
    assert assets.status(asset, target) == "ok"


def test_require_returns_a_verified_path_or_explains_the_fix(tmp_path, monkeypatch):
    asset, _ = make_asset(tmp_path)
    monkeypatch.setattr(assets, "ASSETS", (asset,))
    target = tmp_path / "models"
    with pytest.raises(FileNotFoundError, match="faceguard setup"):
        assets.require(asset.name, target)
    assets.download(asset, target)
    assert assets.require(asset.name, target) == target / asset.name
    (target / asset.name).write_bytes(b"tampered")
    with pytest.raises(AssetError, match="--force"):
        assets.require(asset.name, target)


def test_unknown_asset_name_lists_the_known_ones():
    with pytest.raises(KeyError, match="face_landmarker.task"):
        assets.get_asset("nope.bin")


def test_models_dir_prefers_argument_then_environment_then_default(tmp_path, monkeypatch):
    monkeypatch.delenv(assets.MODELS_DIR_ENV, raising=False)
    assert assets.models_dir() == assets.Path("models")
    monkeypatch.setenv(assets.MODELS_DIR_ENV, str(tmp_path / "env"))
    assert assets.models_dir() == tmp_path / "env"
    assert assets.models_dir(tmp_path / "arg") == tmp_path / "arg"


def test_the_shipped_asset_table_is_well_formed():
    names = [a.name for a in assets.ASSETS]
    assert len(set(names)) == len(names)
    for a in assets.ASSETS:
        assert a.url.startswith("https://") and a.url.endswith(a.name)
        assert len(a.sha256) == 64 and set(a.sha256) <= set("0123456789abcdef")
        assert a.size > 0 and a.license and a.purpose


def test_cli_setup_downloads_then_check_passes(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from faceguard.cli import app

    first, _ = make_asset(tmp_path, "one.bin", b"1" * 100)
    second, _ = make_asset(tmp_path, "two.bin", b"2" * 200)
    monkeypatch.setattr(assets, "ASSETS", (first, second))
    target = str(tmp_path / "models")
    runner = CliRunner()

    missing = runner.invoke(app, ["setup", "--check", "--dir", target])
    assert missing.exit_code == 1
    assert "missing" in missing.output

    done = runner.invoke(app, ["setup", "--dir", target])
    assert done.exit_code == 0
    assert done.output.count("downloaded") == 2

    again = runner.invoke(app, ["setup", "--dir", target])
    assert again.exit_code == 0 and again.output.count("present") == 2
    assert runner.invoke(app, ["setup", "--check", "--dir", target]).exit_code == 0


def test_cli_setup_reports_a_changed_file_and_fixes_it_with_force(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from faceguard.cli import app

    asset, _ = make_asset(tmp_path)
    monkeypatch.setattr(assets, "ASSETS", (asset,))
    target = tmp_path / "models"
    target.mkdir()
    (target / asset.name).write_bytes(b"old version")
    runner = CliRunner()

    refused = runner.invoke(app, ["setup", "--dir", str(target)])
    assert refused.exit_code == 1
    assert "--force" in refused.output

    fixed = runner.invoke(app, ["setup", "--dir", str(target), "--force"])
    assert fixed.exit_code == 0
    assert assets.status(asset, target) == "ok"


# ── files that are published inside a zip archive ──────────────────────────────────────────


def make_archive_asset(tmp_path, member="inner.onnx", payload=b"model" * 400):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("other.bin", b"not wanted")
        bundle.writestr(member, payload)
    archive = buffer.getvalue()
    source = tmp_path / "server" / "bundle.zip"
    source.parent.mkdir(exist_ok=True)
    source.write_bytes(archive)
    asset = Asset(
        name="p.onnx",
        url=source.as_uri(),
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        license="research only",
        purpose="test",
        member=member,
        archive_sha256=hashlib.sha256(archive).hexdigest(),
        archive_size=len(archive),
        optional=True,
    )
    return asset


def test_a_file_inside_an_archive_is_extracted_and_verified(tmp_path):
    asset = make_archive_asset(tmp_path)
    target = tmp_path / "models"
    assets.download(asset, target)
    assert assets.status(asset, target) == "ok"
    # only the wanted file is written: no archive, no other member, no leftovers
    assert [p.name for p in target.iterdir()] == ["p.onnx"]


def test_archive_with_wrong_hash_is_rejected(tmp_path):
    asset = dataclasses.replace(make_archive_asset(tmp_path), archive_sha256="0" * 64)
    with pytest.raises(AssetError, match="SHA-256"):
        assets.download(asset, tmp_path / "models")
    assert list((tmp_path / "models").iterdir()) == []


def test_member_with_wrong_hash_is_rejected(tmp_path):
    asset = dataclasses.replace(make_archive_asset(tmp_path), sha256="1" * 64)
    with pytest.raises(AssetError, match="inside the archive"):
        assets.download(asset, tmp_path / "models")
    assert list((tmp_path / "models").iterdir()) == []


def test_missing_member_is_an_asset_error(tmp_path):
    asset = dataclasses.replace(make_archive_asset(tmp_path), member="nope.onnx")
    with pytest.raises(AssetError, match="cannot read"):
        assets.download(asset, tmp_path / "models")
    assert list((tmp_path / "models").iterdir()) == []


def test_an_archive_asset_must_pin_its_archive(tmp_path):
    asset = dataclasses.replace(make_archive_asset(tmp_path), archive_sha256=None)
    with pytest.raises(AssetError, match="pin the archive"):
        assets.download(asset, tmp_path / "models")


def test_pretrained_models_are_optional_and_known():
    assert [a.name for a in assets.OPTIONAL_ASSETS] == ["p1_buffalo_l.onnx"]
    assert all(a.optional for a in assets.OPTIONAL_ASSETS)
    assert not any(a.optional for a in assets.ASSETS)
    assert assets.get_asset("p1_buffalo_l.onnx").member == "w600k_r50.onnx"
