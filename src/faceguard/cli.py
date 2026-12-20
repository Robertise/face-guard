"""Command line entry point: `faceguard ...`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from faceguard import __version__, assets, stages  # noqa: F401 - registers the stage types
from faceguard.core import REGISTRY, ConfigError, load_pipeline_config

app = typer.Typer(
    help="FaceGuard: face recognition with liveness, plus a red-team study.", no_args_is_help=True
)
pipeline_app = typer.Typer(help="Inspect pipeline configs.", no_args_is_help=True)
app.add_typer(pipeline_app, name="pipeline")
export_app = typer.Typer(
    help="Convert trained models into files the pipeline runs.", no_args_is_help=True
)
app.add_typer(export_app, name="export")

DEFAULT_CONFIG = Path("configs/pipeline.yaml")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"faceguard {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """FaceGuard command line."""


@pipeline_app.command("check")
def check(
    config: Annotated[Path, typer.Argument(help="Pipeline YAML file.")] = DEFAULT_CONFIG,
    allow_missing: Annotated[
        bool,
        typer.Option(
            "--allow-missing", help="Do not fail when a stage type is not implemented yet."
        ),
    ] = False,
) -> None:
    """Validate a pipeline file and show which stages can be built."""
    try:
        cfg = load_pipeline_config(config)
    except (ConfigError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    missing = 0
    for i, spec in enumerate(cfg.stages, start=1):
        if not spec.enabled:
            status = "disabled"
        elif spec.use in REGISTRY:
            status = "ok"
        else:
            status = "not implemented"
            missing += 1
        typer.echo(f"{i}. {spec.name:<14} use={spec.use:<14} {status}")
    if missing and not allow_missing:
        typer.echo(
            f"{missing} stage type(s) are not implemented yet (use --allow-missing to accept).",
            err=True,
        )
        raise typer.Exit(code=1)


def _megabytes(size: int) -> str:
    return f"{size / 1_000_000:.1f} MB"


@app.command()
def setup(
    directory: Annotated[
        Path | None,
        typer.Option("--dir", help="Models folder (default: $FACEGUARD_MODELS_DIR or ./models)."),
    ] = None,
    check: Annotated[
        bool, typer.Option("--check", help="Only verify the files; download nothing.")
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="Replace files that differ from the pinned version.")
    ] = False,
) -> None:
    """Download the model files the pipeline needs and verify them against pinned hashes."""
    target = assets.models_dir(directory)
    typer.echo(f"models folder: {target.resolve()}")
    failed = 0
    for asset in assets.ASSETS:
        try:
            state = (
                assets.status(asset, target) if check else assets.ensure(asset, target, force=force)
            )
        except assets.AssetError as exc:
            typer.echo(f"error: {exc}", err=True)
            failed += 1
            continue
        typer.echo(f"{state:<10} {asset.name:<32} {_megabytes(asset.size):>8}  {asset.license}")
        if check and state != "ok":
            failed += 1
    if failed:
        if check:
            typer.echo(
                "run `faceguard setup` to download missing files "
                "(add --force to replace changed ones)",
                err=True,
            )
        raise typer.Exit(code=1)


@export_app.command("liveness")
def export_liveness_cmd(
    checkpoint: Annotated[
        Path, typer.Option(help="PyTorch checkpoint of the liveness network.")
    ] = Path("checkpoints/liveness_best.pth"),
    out: Annotated[
        Path | None,
        typer.Option(help="Output file (default: <models folder>/liveness.onnx)."),
    ] = None,
    frames: Annotated[
        Path | None,
        typer.Option(help="Folder of face photos to check the export on, besides random crops."),
    ] = None,
) -> None:
    """Export the liveness network to ONNX and check it gives the same answers as PyTorch."""
    try:
        from faceguard.models import export as export_module
    except ImportError as exc:
        typer.echo(
            f"error: {exc}\ninstall the export tools with `pip install -e .[export]`", err=True
        )
        raise typer.Exit(code=1) from exc
    if not checkpoint.is_file():
        typer.echo(f"error: checkpoint not found: {checkpoint}", err=True)
        raise typer.Exit(code=1)
    target = out or assets.models_dir(None) / "liveness.onnx"
    crops = export_module.crops_from_folder(frames) if frames else None
    try:
        report = export_module.export_liveness(checkpoint, target, crops)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"wrote {report.onnx_path}")
    typer.echo(
        f"checked {report.inputs_checked} inputs: max logit difference "
        f"{report.max_logit_diff:.2e}, max p(live) difference {report.max_p_live_diff:.2e}, "
        f"decisions {'agree' if report.decisions_agree else 'DIFFER'}"
    )


if __name__ == "__main__":
    app()
