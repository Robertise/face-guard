"""Command line entry point: `faceguard ...`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from faceguard import __version__
from faceguard.core import REGISTRY, ConfigError, load_pipeline_config

app = typer.Typer(
    help="FaceGuard: face recognition with liveness, plus a red-team study.", no_args_is_help=True
)
pipeline_app = typer.Typer(help="Inspect pipeline configs.", no_args_is_help=True)
app.add_typer(pipeline_app, name="pipeline")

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


if __name__ == "__main__":
    app()
