"""Command line entry point: `faceguard ...`."""

from __future__ import annotations

import json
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
eval_app = typer.Typer(help="Measure pipeline parts on recorded data.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")
train_app = typer.Typer(help="Prepare data and train recognition models.", no_args_is_help=True)
app.add_typer(train_app, name="train")

DEFAULT_CONFIG = Path("configs/pipeline.yaml")


def _warn(message: str) -> None:
    """Print a problem on stderr; if the terminal has no usable stderr, print it on stdout."""
    try:
        typer.echo(message, err=True)
    except OSError:  # for example "Windows error 6" when the console handle is invalid
        typer.echo(message)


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
        _warn(f"error: {exc}")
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
        _warn(f"{missing} stage type(s) are not implemented yet (use --allow-missing to accept).")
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
    with_pretrained: Annotated[
        bool,
        typer.Option(
            "--with-pretrained",
            help="Also fetch the pretrained reference recognizer P1 (170 MB, non-commercial).",
        ),
    ] = False,
) -> None:
    """Download the model files the pipeline needs and verify them against pinned hashes."""
    target = assets.models_dir(directory)
    typer.echo(f"models folder: {target.resolve()}")
    failed = 0
    wanted = list(assets.ASSETS) + (list(assets.OPTIONAL_ASSETS) if with_pretrained else [])
    for asset in wanted:
        try:
            state = (
                assets.status(asset, target) if check else assets.ensure(asset, target, force=force)
            )
        except assets.AssetError as exc:
            _warn(f"error: {exc}")
            failed += 1
            continue
        typer.echo(f"{state:<10} {asset.name:<32} {_megabytes(asset.size):>8}  {asset.license}")
        if check and state != "ok":
            failed += 1
    if not with_pretrained:
        names = ", ".join(a.name for a in assets.OPTIONAL_ASSETS)
        typer.echo(
            f"skipped    optional non-commercial reference model(s): {names} (--with-pretrained)"
        )
    if failed:
        if check:
            _warn(
                "run `faceguard setup` to download missing files "
                "(add --force to replace changed ones)"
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
        _warn(f"error: {exc}\ninstall the export tools with `pip install -e .[export]`")
        raise typer.Exit(code=1) from exc
    if not checkpoint.is_file():
        _warn(f"error: checkpoint not found: {checkpoint}")
        raise typer.Exit(code=1)
    target = out or assets.models_dir(None) / "liveness.onnx"
    crops = export_module.crops_from_folder(frames) if frames else None
    try:
        report = export_module.export_liveness(checkpoint, target, crops)
    except RuntimeError as exc:
        _warn(f"error: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(f"wrote {report.onnx_path}")
    typer.echo(
        f"checked {report.inputs_checked} inputs: max logit difference "
        f"{report.max_logit_diff:.2e}, max p(live) difference {report.max_p_live_diff:.2e}, "
        f"decisions {'agree' if report.decisions_agree else 'DIFFER'}"
    )


@eval_app.command("liveness")
def eval_liveness_cmd(
    data: Annotated[
        Path, typer.Option(help="Folder with the recorded clips (manifest.csv per session).")
    ] = Path("data/liveness_capture"),
    out: Annotated[
        Path, typer.Option(help="Folder for frames.csv, summary.json, meta.json.")
    ] = Path("results/liveness/replay"),
    config: Annotated[
        Path, typer.Option(help="Pipeline config the stage parameters come from.")
    ] = (DEFAULT_CONFIG),
    models_dir: Annotated[
        Path | None, typer.Option("--models-dir", help="Folder with liveness.onnx and the models.")
    ] = None,
    legacy: Annotated[
        Path | None,
        typer.Option(help="A legacy frames.csv to compare per-frame results with (optional)."),
    ] = None,
    legacy_column: Annotated[
        str, typer.Option(help="Column of the legacy file that holds p(live).")
    ] = "p_run3",
    jpeg_quality: Annotated[
        int,
        typer.Option(
            min=0, max=100, help="Re-compress every frame as JPEG first (0 = off; legacy used 95)."
        ),
    ] = 0,
    max_frames: Annotated[
        int | None, typer.Option(min=1, help="Only the first N frames of every clip (quick test).")
    ] = None,
) -> None:
    """Replay recorded real/spoof clips through the front-end and liveness and score them."""
    from faceguard.eval import liveness as liveness_eval

    try:
        summary = liveness_eval.run_eval(
            data,
            out,
            config_path=config,
            models_dir=models_dir,
            legacy_csv=legacy,
            legacy_column=legacy_column,
            jpeg_quality=jpeg_quality,
            max_frames=max_frames,
            progress=typer.echo,
        )
    except (liveness_eval.EvalError, FileNotFoundError) as exc:
        _warn(f"error: {exc}")
        raise typer.Exit(code=2) from exc
    typer.echo("")
    typer.echo(liveness_eval.format_table(summary))
    comparison = summary.get("legacy_comparison")
    if comparison:
        typer.echo(
            f"\nlegacy comparison on {comparison['frames_matched']} frames: face in both "
            f"{comparison['face_in_both']}, only new {comparison['face_only_in_new']}, only "
            f"legacy {comparison['face_only_in_legacy']}; max box difference "
            f"{comparison['max_box_diff_px']} px; p(live) difference median "
            f"{comparison['p_live_diff_median']}, max {comparison['p_live_diff_max']}; decisions "
            f"agree {comparison['decisions_agree']}/{comparison['decisions_compared']}"
        )
    typer.echo(f"\nwrote {out}/summary.json, frames.csv, meta.json")
    if not summary["meets_targets"]:
        _warn("some scenarios are below their target (see the table)")
        raise typer.Exit(code=1)


@export_app.command("recognition")
def export_recognition_cmd(
    checkpoint: Annotated[Path, typer.Option(help="Training checkpoint (best.pt).")],
    name: Annotated[str, typer.Option(help="Model name: r1 (light) or r2 (accurate).")] = "r2",
    out: Annotated[
        Path | None, typer.Option(help="Output file (default: <models folder>/<name>.onnx).")
    ] = None,
) -> None:
    """Export a trained recognizer to ONNX and check it gives the same embeddings as PyTorch."""
    if name not in ("r1", "r2"):
        _warn("error: --name must be r1 or r2 (p1 and p2 are pretrained, not exported)")
        raise typer.Exit(code=2)
    try:
        from faceguard.models import export_recognition as export_module
    except ImportError as exc:
        _warn(f"error: {exc}\ninstall the export tools with `pip install -e .[export]`")
        raise typer.Exit(code=1) from exc
    if not checkpoint.is_file():
        _warn(f"error: checkpoint not found: {checkpoint}")
        raise typer.Exit(code=1)
    target = out or assets.models_dir(None) / f"{name}.onnx"
    try:
        report = export_module.export_recognition(checkpoint, target)
    except (RuntimeError, ValueError) as exc:
        _warn(f"error: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(f"wrote {report.onnx_path}")
    typer.echo(
        f"{report.backbone}, {report.parameters / 1e6:.1f}M parameters; checked "
        f"{report.inputs_checked} inputs: max embedding difference "
        f"{report.max_embedding_diff:.2e}, min cosine {report.min_cosine:.6f}"
    )


@train_app.command("inspect")
def train_inspect_cmd(
    path: Annotated[Path, typer.Argument(help="A downloaded dataset folder.")],
) -> None:
    """Find where the people folders are inside a download, and count people and photos."""
    from faceguard.train import data as train_data

    try:
        root, people, photos = train_data.find_identity_root(path)
    except train_data.DataError as exc:
        _warn(f"error: {exc}")
        raise typer.Exit(code=2) from exc
    typer.echo(f"people folders: {root}")
    typer.echo(f"{people} people, {photos} photos ({photos / people:.1f} per person)")
    typer.echo(f"next: faceguard train prepare --source {root}")


@train_app.command("prepare")
def train_prepare_cmd(
    source: Annotated[Path, typer.Option(help="Folder with one sub-folder of photos per person.")],
    out: Annotated[Path, typer.Option(help="Where to write the decoded array.")] = Path(
        "data/train_arrays"
    ),
    exclude: Annotated[
        Path | None,
        typer.Option(help="Text file of identity folder names to leave out, one per line."),
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="Decoding threads.")] = 8,
) -> None:
    """Decode a folder of face photos once into one array that training reads quickly."""
    from faceguard.train import data as train_data

    names = []
    if exclude is not None:
        if not exclude.is_file():
            _warn(f"error: exclude file not found: {exclude}")
            raise typer.Exit(code=2)
        names = [line.strip() for line in exclude.read_text().splitlines() if line.strip()]
    try:
        info = train_data.build_array(
            source, out, exclude=names, workers=workers, progress=typer.echo
        )
    except train_data.DataError as exc:
        _warn(f"error: {exc}")
        raise typer.Exit(code=2) from exc
    typer.echo(
        f"wrote {out}: {info['images']} photos of {info['identities']} people "
        f"({len(names)} identities excluded)"
    )


@train_app.command("run")
def train_run_cmd(
    config: Annotated[Path, typer.Argument(help="Training YAML file (see configs/train).")],
    out_dir: Annotated[Path | None, typer.Option(help="Override the output folder.")] = None,
    data_dir: Annotated[
        Path | None, typer.Option(help="Override the decoded dataset folder.")
    ] = None,
    bench_dir: Annotated[Path | None, typer.Option(help="Override the benchmark folder.")] = None,
    epochs: Annotated[int | None, typer.Option(min=1, help="Override the epoch count.")] = None,
    max_steps: Annotated[
        int | None, typer.Option(min=1, help="Stop after this many steps (smoke test).")
    ] = None,
    no_resume: Annotated[bool, typer.Option("--no-resume", help="Start over.")] = False,
) -> None:
    """Train (or resume) a recognition model."""
    try:
        from faceguard.train import data as train_data
        from faceguard.train.config import TrainConfigError, load_train_config
        from faceguard.train.loop import train
    except ImportError as exc:
        _warn(f"error: {exc}\ninstall the training tools with `pip install -e .[train]`")
        raise typer.Exit(code=1) from exc
    try:
        cfg = load_train_config(
            config,
            out_dir=str(out_dir) if out_dir else None,
            data_dir=str(data_dir) if data_dir else None,
            bench_dir=str(bench_dir) if bench_dir else None,
            epochs=epochs,
            max_steps=max_steps,
            resume=False if no_resume else None,
        )
        summary = train(cfg, progress=typer.echo)
    except (TrainConfigError, train_data.DataError, FileNotFoundError) as exc:
        _warn(f"error: {exc}")
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps({k: v for k, v in summary.items() if k != "last_scores"}, indent=2))


@train_app.command("audit-overlap")
def train_audit_cmd(
    source: Annotated[Path, typer.Option(help="Training photos: one sub-folder per person.")],
    bins: Annotated[Path, typer.Option(help="Folder with the benchmark .bin files.")] = Path(
        "data/benchmarks"
    ),
    out: Annotated[Path, typer.Option(help="Folder for the report and exclude.txt.")] = Path(
        "results/recognition/overlap"
    ),
    models_dir: Annotated[Path | None, typer.Option("--models-dir")] = None,
    threshold: Annotated[float, typer.Option(help="Cosine above which a photo matches.")] = 0.45,
    min_hits: Annotated[int, typer.Option(min=1, help="Matching photos needed to flag.")] = 2,
    per_class: Annotated[int, typer.Option(min=1, help="Photos averaged per person.")] = 5,
    threads: Annotated[int, typer.Option(min=1, help="CPU threads for the model.")] = 4,
) -> None:
    """List training people who also appear in the benchmarks (uses the pretrained P1 model)."""
    from faceguard.eval import benchmarks as bm
    from faceguard.recognition import overlap
    from faceguard.recognition.embedders import OnnxEmbedder, embed_images
    from faceguard.stages.recognition import model_path
    from faceguard.train import data as train_data

    try:
        model_file = model_path("p1", models_dir)
        embedder = OnnxEmbedder(model_file, threads=threads, name="p1")
        scan = train_data.scan_image_folder(source)
        files = bm.find_benchmarks(bins)
        if not files:
            raise FileNotFoundError(f"no benchmark .bin files in {bins}")
    except (FileNotFoundError, train_data.DataError) as exc:
        _warn(f"error: {exc}\n(P1 comes from `faceguard setup --with-pretrained`)")
        raise typer.Exit(code=2) from exc
    folders: dict[str, list[Path]] = {}
    for path, label in zip(scan.paths, scan.labels, strict=True):
        folders.setdefault(scan.classes[label], []).append(path)
    names, centroids = overlap.class_centroids(embedder, folders, per_class, progress=typer.echo)
    probes = {}
    for file in files:
        bench = bm.load_benchmark(file)
        typer.echo(f"embedding {bench.name}: {len(bench.images)} photos")
        probes[bench.name] = embed_images(embedder, list(bench.images), flip=False)
    suspects = overlap.find_suspects(names, centroids, probes, threshold, min_hits)
    out.mkdir(parents=True, exist_ok=True)
    (out / "exclude.txt").write_text("".join(f"{s.identity}\n" for s in suspects))
    report = {
        "identities": len(names),
        "threshold": threshold,
        "min_hits": min_hits,
        "benchmarks": list(probes),
        "suspects": [_suspect_row(s) for s in suspects],
    }
    (out / "overlap.json").write_text(json.dumps(report, indent=2))
    typer.echo(f"{len(suspects)} of {len(names)} identities overlap a benchmark; see {out}")


def _suspect_row(suspect) -> dict:
    return {
        "identity": suspect.identity,
        "hits": suspect.hits,
        "best_score": round(suspect.best_score, 4),
        "best_source": suspect.best_source,
    }


@eval_app.command("recognition")
def eval_recognition_cmd(
    models: Annotated[
        str, typer.Option(help="Comma-separated: r1, r2, p1, p2 (missing files are skipped).")
    ] = "r1,r2,p1,p2",
    bins: Annotated[Path | None, typer.Option(help="Folder with lfw.bin, cfp_fp.bin ...")] = Path(
        "data/benchmarks"
    ),
    lfw: Annotated[
        Path | None, typer.Option(help="LFW folder with lfw_funneled/ and pairs.txt.")
    ] = Path("data/public/lfw/lfw_home"),
    course: Annotated[
        Path | None, typer.Option(help="Course data folder with verification_pairs_val.txt.")
    ] = Path("data/dataset_original"),
    out: Annotated[Path, typer.Option(help="Folder for summary.json and table.md.")] = Path(
        "results/recognition/eval"
    ),
    models_dir: Annotated[Path | None, typer.Option("--models-dir")] = None,
    legacy: Annotated[
        bool, typer.Option("--legacy", help="Also score the old recognizer (needs the old env).")
    ] = False,
    no_flip: Annotated[
        bool, typer.Option("--no-flip", help="Skip the mirrored-image trick.")
    ] = False,
    max_photos: Annotated[
        int | None, typer.Option(min=100, help="Only the first N LFW photos (quick test).")
    ] = None,
    threads: Annotated[int, typer.Option(min=1, help="CPU threads for the models.")] = 1,
) -> None:
    """Score the recognizers on the benchmarks, end-to-end LFW, the course set and CPU speed."""
    from faceguard.eval import recognition as rec_eval
    from faceguard.recognition.embedders import OnnxEmbedder
    from faceguard.stages.recognition import model_path

    embedders, files = {}, {}
    try:
        for name in [m.strip() for m in models.split(",") if m.strip()]:
            path = model_path(name, models_dir)
            if not path.is_file():
                _warn(f"skipping {name}: {path.name} not found in {path.parent}")
                continue
            embedders[name], files[name] = OnnxEmbedder(path, threads=threads, name=name), path
        if legacy:
            embedders["old"] = rec_eval.legacy_embedder()
        if not embedders:
            raise rec_eval.EvalError(
                "no model to score; export r1/r2 or run setup --with-pretrained"
            )
        aligner, close = (None, lambda: None)
        if lfw and lfw.is_dir():
            aligner, close = rec_eval.default_aligner(models_dir)
        try:
            results = rec_eval.evaluate_models(
                embedders,
                bins_dir=bins if bins and bins.is_dir() else None,
                lfw_dir=lfw if lfw and lfw.is_dir() else None,
                course_dir=course if course and course.is_dir() else None,
                aligner=aligner,
                out_dir=out,
                model_files=files,
                flip=not no_flip,
                max_photos=max_photos,
                progress=typer.echo,
            )
        finally:
            close()
    except (rec_eval.EvalError, ValueError, FileNotFoundError) as exc:
        _warn(f"error: {exc}")
        raise typer.Exit(code=2) from exc
    table = rec_eval.format_table(results)
    (out / "table.md").write_text(table + "\n")
    typer.echo("")
    typer.echo(table)
    typer.echo(f"\nwrote {out}/summary.json and table.md")


if __name__ == "__main__":
    app()
