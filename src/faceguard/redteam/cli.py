"""``faceguard redteam ...``: every red-team command, grouped by what it does.

Each command forwards its flags, unchanged, to the ``main()`` of the module that implements it,
so a command line stored in a recorded run's ``meta.json`` maps one-to-one onto a command here:

    python -m innovation.attacks.adv_glasses.optimize --steps 3000 ...
    faceguard redteam attack optimize --steps 3000 ...

Use ``faceguard redteam <group> <command> --help`` for the flags of one command. The modules
import torch, so they load only when a command runs and ``faceguard --help`` stays fast.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable

import typer

#: group -> command -> (module, one-line help)
COMMANDS: dict[str, dict[str, tuple[str, str]]] = {
    "attack": {
        "optimize": ("faceguard.redteam.attack.optimize", "Optimise a glasses pattern against the recogniser."),
        "evaluate": ("faceguard.redteam.attack.evaluate", "Score a stored pattern on held-out sessions."),
        "ladder": ("faceguard.redteam.attack.ladder", "Run the pre-registered configuration ladder."),
        "export": ("faceguard.redteam.attack.export", "Export a pattern as a print sheet and preview."),
        "printability": ("faceguard.redteam.attack.printability", "Printer colour chart and colour map."),
    },
    "analysis": {
        "signatures": ("faceguard.redteam.analysis.signatures", "Where does the fake identity live? (S1 to S3)"),
    },
    "defense": {
        "prepare": ("faceguard.redteam.defense.prepare", "Cut LFW crops for the purifier."),
        "prepare-landmarks": ("faceguard.redteam.defense.prepare_landmarks", "Add landmarks to the LFW crops."),
        "prepare-faces": ("faceguard.redteam.defense.prepare_faces", "Cut crops from another face set."),
        "band": ("faceguard.redteam.defense.band", "Build the glasses band template."),
        "maskset": ("faceguard.redteam.defense.maskset", "Build the certified mask set (glasses, lower face, forehead)."),
        "train-purifier": ("faceguard.redteam.defense.train_purifier", "Train the band purifier."),
        "eval-purifier": ("faceguard.redteam.defense.eval_purifier", "Evaluate the purifier."),
        "adaptive": ("faceguard.redteam.defense.adaptive", "Adaptive ring attacker against the purifier."),
        "train-inpainter": ("faceguard.redteam.defense.train_inpainter", "Train the multi-mask inpainter."),
        "train-student": ("faceguard.redteam.defense.train_student", "Train the masked-face student recogniser."),
        "eval-certified": ("faceguard.redteam.defense.eval_certified", "Evaluate the certified multi-mask defense."),
    },
    "demo": {
        "render": ("faceguard.redteam.demo.render", "Render a demo video of an attack and the defenses."),
    },
    "tools": {
        "build-gallery": ("faceguard.redteam.tools.build_gallery", "Build the LFW gallery of enrolled identities."),
        "frame-mask": ("faceguard.redteam.tools.frame_mask", "Cut the glasses frame mask from a photo."),
    },
}

redteam_app = typer.Typer(
    help="Red-team study: adversarial glasses, two defenses and their evaluation.",
    no_args_is_help=True,
)

_FORWARD = {"allow_extra_args": True, "ignore_unknown_options": True, "help_option_names": []}


def run_module(module: str, args: list[str], prog: str) -> None:
    """Call ``module.main()`` with ``args`` as its command line."""
    try:
        target: Callable[[], object] = importlib.import_module(module).main
    except ImportError as exc:
        typer.echo(f"error: {exc}\ninstall the red-team tools with `pip install -e .[redteam]`", err=True)
        raise typer.Exit(code=1) from exc
    saved = sys.argv
    sys.argv = [prog, *args]
    try:
        target()
    finally:
        sys.argv = saved


def _register(group: typer.Typer, group_name: str, name: str, module: str, help_text: str) -> None:
    @group.command(name, help=help_text + " (all flags are forwarded; add --help for them)",
                   context_settings=_FORWARD)
    def command(ctx: typer.Context) -> None:
        run_module(module, list(ctx.args), " ".join(f"faceguard redteam {group_name} {name}".split()))


for _group_name, _commands in COMMANDS.items():
    _group = typer.Typer(help=f"Red team: {_group_name}.", no_args_is_help=True)
    for _name, (_module, _help) in _commands.items():
        _register(_group, _group_name, _name, _module, _help)
    redteam_app.add_typer(_group, name=_group_name)

_register(
    redteam_app, "", "transfer", "faceguard.redteam.eval.transfer",
    "Replay the stored attacks against R1, R2 and P1: do they work on models they never saw?",
)
