from typer.testing import CliRunner

from faceguard import __version__
from faceguard.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_check_fails_while_stages_are_missing_unless_allowed():
    strict = runner.invoke(app, ["pipeline", "check", "configs/pipeline.yaml"])
    assert strict.exit_code == 1
    relaxed = runner.invoke(app, ["pipeline", "check", "configs/pipeline.yaml", "--allow-missing"])
    assert relaxed.exit_code == 0
    assert "liveness" in relaxed.output and "not implemented" in relaxed.output
    assert "frontend       use=frontend       ok" in relaxed.output
    assert "disabled" in relaxed.output


def test_check_reports_a_missing_file_with_exit_code_2(tmp_path):
    result = runner.invoke(app, ["pipeline", "check", str(tmp_path / "nope.yaml")])
    assert result.exit_code == 2


def test_export_liveness_reports_a_missing_checkpoint(tmp_path):
    result = runner.invoke(app, ["export", "liveness", "--checkpoint", str(tmp_path / "nope.pth")])
    assert result.exit_code == 1
    assert "checkpoint not found" in result.output or "install the export tools" in result.output
