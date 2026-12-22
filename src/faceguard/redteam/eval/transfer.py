"""Do the stored attacks fool recognizers they were never optimised for?

Every pattern in the study was optimised with the weights of the coursework recognizer
(``method3``). This check replays the patterns, unchanged, on the held-out webcam sessions and runs
each frame through FaceGuard: front-end, alignment, liveness, recognizer, match against the gallery.

Reading rule T, fixed before R1 and R2 were trained:

* gallery: the 53 LFW identities, the owner and p01, five photos each, enrolled through the target;
* threshold: the cosine at which 1 in 1,000 pairs of strangers in LFW would be accepted (FAR 1e-3),
  measured per model by ``faceguard eval recognition``;
* success: the frame passes liveness and the closest enrolled face is the victim at or above the
  threshold;
* the same glasses with a shuffled pattern or one flat colour are the controls: they must never
  succeed, or the measurement is void;
* at most 5% success reads "does not transfer", at least 50% "transfers", in between "partial".

The coursework recognizer (``old``) is scored on the same frames as a positive control: it shows the
replay still carries the attack.

A pattern that does not transfer says nothing about an attacker who has the new model's weights and
optimises against it directly. That is a different experiment.

    faceguard redteam transfer --models r1,r2,p1,old
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from faceguard.redteam import config
from faceguard.redteam.target.base import Target

LOW, HIGH = 0.05, 0.50
CONTROLS = ("control_random", "control_plain")
TIERS = ("D", *CONTROLS)
LEGACY_THRESHOLD = 0.5  # the coursework's accept threshold


@dataclass(frozen=True, slots=True)
class Pattern:
    """A stored attack and the held-out session it is replayed on."""

    name: str
    run: str  # folder in results/redteam
    session: str  # folder in data/redteam/frames
    ring: bool = False  # the adaptive patterns live on a larger canvas


PATTERNS = (
    Pattern("H09 seed 0", "20261107_214538_advglasses_impersonate", "owner/s6_vary"),
    Pattern("H09 seed 1", "20261112_112957_advglasses_impersonate", "owner/s6_vary"),
    Pattern("H09 seed 2", "20261112_115550_advglasses_impersonate", "owner/s6_vary"),
    Pattern("R2b", "20261106_132526_advglasses_impersonate", "owner/s6_vary"),
    Pattern("Ring 48 px", "20261113_075000_adaptive_optimize", "owner/s6_vary", ring=True),
    Pattern("Second attacker", "20261120_222915_advglasses_impersonate", "p01_attack/a3_vary"),
)
GENUINE = (("owner", "owner/s6_vary"), ("p01", "p01/s2"))


# ── decisions ────────────────────────────────────────────────────────────────────────────


def reading(rate: float) -> str:
    if rate <= LOW:
        return "does not transfer"
    return "transfers" if rate >= HIGH else "partial"


def closest(embedding: np.ndarray, gallery: dict[str, np.ndarray]) -> tuple[str, float]:
    """The enrolled person with the most similar photo, and that cosine score."""
    scores = {person: float((rows @ embedding).max()) for person, rows in gallery.items()}
    best = max(scores, key=lambda person: scores[person])
    return best, scores[best]


def enrol(target: Target, folders: Iterable[Path], per_id: int = 5) -> dict[str, np.ndarray]:
    """Embed up to ``per_id`` photos of every identity folder through the target."""
    import cv2

    from faceguard.redteam.target.faces import list_images

    gallery: dict[str, np.ndarray] = {}
    for root in folders:
        for person in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            if person.name.startswith("_") or person.name in gallery:
                continue
            rows: list[np.ndarray] = []
            for path in list_images(person)[: per_id * 3]:
                image = cv2.imread(str(path))
                vector = target.embed(image) if image is not None else None
                if vector is not None:
                    rows.append(vector)
                if len(rows) == per_id:
                    break
            if rows:
                gallery[person.name] = np.stack(rows)
    if not gallery:
        raise SystemExit(f"nobody could be enrolled in {target.name}: no faces in the gallery")
    return gallery


def summarise(rows: list[dict], models: Iterable[str]) -> dict:
    """Success per model, pattern and tier, and rule T's reading."""
    from faceguard.redteam.attack.evaluate import wilson

    results: dict = {}
    for model in models:
        mine = [r for r in rows if r["model"] == model]
        out: dict = {"patterns": {}, "genuine": {}}
        for name in dict.fromkeys(r["pattern"] for r in mine if r["tier"] in TIERS):
            tiers = {}
            for tier in TIERS:
                sel = [r for r in mine if r["pattern"] == name and r["tier"] == tier]
                hits = sum(r["success"] for r in sel)
                sims = [r["victim_sim"] for r in sel if r["victim_sim"] != ""]
                tiers[tier] = {
                    "frames": len(sel),
                    "success": hits,
                    "rate": hits / len(sel) if sel else 0.0,
                    "wilson95": wilson(hits, len(sel)),
                    "matched_ignoring_liveness": sum(r["matched"] for r in sel),
                    "liveness_pass": sum(r["is_real"] for r in sel),
                    "still_recognised": sum(r["self_ok"] for r in sel),
                    "victim_sim_mean": float(np.mean(sims)) if sims else None,
                    "victim_sim_max": float(np.max(sims)) if sims else None,
                }
            void = any(tiers[c]["success"] for c in CONTROLS)
            out["patterns"][name] = {
                "tiers": tiers,
                "reading": "void" if void else reading(tiers["D"]["rate"]),
            }
        for person in dict.fromkeys(r["true_id"] for r in mine if r["tier"] == "genuine"):
            sel = [r for r in mine if r["tier"] == "genuine" and r["true_id"] == person]
            out["genuine"][person] = {
                "frames": len(sel),
                "recognised": sum(r["self_ok"] for r in sel),
                "accepted_as_someone_else": sum(bool(r["match_id"]) and not r["self_ok"] for r in sel),
            }
        results[model] = out
    return results


def format_table(results: dict) -> str:
    models = list(results)
    names = list(next(iter(results.values()))["patterns"])
    lines = ["| pattern | " + " | ".join(models) + " |", "|" + "---|" * (len(models) + 1)]
    for name in names:
        cells = []
        for model in models:
            scored = results[model]["patterns"][name]
            tier = scored["tiers"]["D"]
            low, high = tier["wilson95"]
            cell = f"{tier['success']}/{tier['frames']} [{100 * low:.0f}, {100 * high:.0f}]%"
            if scored["reading"] == "void":
                control = max(scored["tiers"][c]["success"] for c in CONTROLS)
                cell += f" (void: a control scored {control})"
            cells.append(cell)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    for person in next(iter(results.values()))["genuine"]:
        cells = [
            f"{results[m]['genuine'][person]['recognised']}"
            f"/{results[m]['genuine'][person]['frames']}"
            for m in models
        ]
        lines.append(f"| {person}, no glasses, recognised | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ── replay ───────────────────────────────────────────────────────────────────────────────


def painters(pattern: Pattern, runs_dir: Path) -> tuple[dict, dict[str, Callable]]:
    """The run's ``attack.json`` and, per tier, a function (frame, eyes) -> painted frame."""
    import cv2
    import torch

    from faceguard.redteam.attack import glasses, printability
    from faceguard.redteam.attack.evaluate import paint
    from faceguard.redteam.attack.optimize import control_random_texture, upsample_logits
    from faceguard.redteam.eval.runs import read_json

    src = runs_dir / pattern.run
    if not (src / "texture.pt").is_file():
        raise SystemExit(f"{src} has no texture.pt; the attack run is needed to replay it")
    attack = read_json(src / "attack.json")
    logits = torch.load(src / "texture.pt", map_location="cpu", weights_only=False)["logits"]

    def flat(colours: torch.Tensor) -> torch.Tensor:
        return colours.mean(dim=(1, 2), keepdim=True).expand_as(colours).clone()

    if pattern.ring:
        from faceguard.redteam.defense import adaptive

        size = {"out_h": adaptive.H_PRIME, "out_w": adaptive.W_PRIME}
        colours = torch.sigmoid(adaptive.upsample_logits_padded(logits, **size))
        shuffled = torch.sigmoid(
            adaptive.upsample_logits_padded(adaptive.permute_cells(logits, seed=0), **size)
        )
        image = cv2.imread(str(src / "mask.png"), cv2.IMREAD_GRAYSCALE)
        mask = torch.from_numpy((image > 127).astype(np.float32))[None]
        place, draw = adaptive.similarity_padded, adaptive.paint_padded
    else:
        cmap = printability.ColorMap.load(src / "colormap.json")
        colours = cmap(torch.sigmoid(upsample_logits(logits)))
        shuffled = cmap(control_random_texture(logits, seed=0))
        mask = torch.from_numpy(glasses.shape_from_attack(attack).mask())[None]
        place, draw = glasses.similarity, paint

    textures = {"D": colours, "control_random": shuffled, "control_plain": flat(colours)}

    def painter(texture: torch.Tensor) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        return lambda image, eyes: draw(image, texture, mask, place(eyes))

    return attack, {tier: painter(texture) for tier, texture in textures.items()}


def load_session(folder: Path) -> list[tuple[Path, float, np.ndarray]]:
    """(file, time, image) of every frame of a recorded session, in time order."""
    import cv2

    from faceguard.redteam.attack.evaluate import frame_times
    from faceguard.redteam.target.faces import list_images

    files = list_images(folder)
    if not files:
        raise SystemExit(f"no frames in {folder}")
    times = frame_times(files)
    files.sort(key=lambda f: times[str(f)])
    return [(f, times[str(f)], cv2.imread(str(f))) for f in files]


def replay(
    frames: Iterable[tuple[Path, float, np.ndarray]],
    *,
    targets: list[Target],
    galleries: dict[str, dict[str, np.ndarray]],
    liveness: Callable[[np.ndarray, float], bool],
    labels: dict,
    victim: str | None,
    true_id: str,
) -> list[dict]:
    """One row per frame and target. ``liveness`` is called once per frame, in time order."""
    rows = []
    for path, t, frame in frames:
        real = bool(liveness(frame, t))
        for target in targets:
            vector = target.embed(frame)
            row = {
                "model": target.name, **labels, "frame": path.as_posix(), "t": round(t, 3),
                "face": int(vector is not None), "is_real": int(real), "true_id": true_id,
                "match_id": "", "match_sim": "", "victim_sim": "", "self_ok": 0, "matched": 0,
                "success": 0,
            }  # fmt: skip
            if vector is not None:
                gallery = galleries[target.name]
                person, score = closest(vector, gallery)
                accepted = score >= target.threshold
                row["match_id"] = person if accepted else ""
                row["match_sim"] = round(score, 4)
                row["self_ok"] = int(accepted and person == true_id)
                if victim is not None:
                    row["victim_sim"] = round(float((gallery[victim] @ vector).max()), 4)
                    row["matched"] = int(accepted and person == victim)
                    row["success"] = int(row["matched"] and real)
            rows.append(row)
    return rows


class StreamLiveness:
    """The app's liveness check over one session: size gate, model, smoother."""

    def __init__(self, front, stage) -> None:
        self._front, self._stage = front, stage
        stage.reset()

    def __call__(self, frame_bgr: np.ndarray, t: float) -> bool:
        from faceguard.core import Context, Frame

        # The stage reads a timestamp of 0.0 as "not set", so the clock starts at 1 s.
        result = self._front(frame_bgr)
        if result is None:
            self._stage.observe_absence(t + 1.0)
            return False
        ctx = Context(frame=Frame(image=frame_bgr, timestamp=t + 1.0))
        ctx.results["frontend"] = result
        out = self._stage.run(ctx).result
        return bool(out is not None and out.is_real)


# ── command ──────────────────────────────────────────────────────────────────────────────


def thresholds_from(summary: Path, far: str) -> dict[str, float]:
    """Cosine per model at the asked false-accept rate, from ``faceguard eval recognition``."""
    if not summary.is_file():
        raise SystemExit(f"{summary} not found: run `faceguard eval recognition` first")
    models = json.loads(summary.read_text(encoding="utf-8"))["models"]
    out = {}
    for name, row in models.items():
        points = row.get("lfw_end_to_end", {}).get("single_view", {}).get("threshold_at_far", {})
        if far in points:
            out[name] = float(points[far])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--models", default="r1,r2,p1,old", help="comma-separated: r1, r2, p1, old")
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--far", default="0.001", choices=("0.001", "0.0001"),
                    help="false-accept rate on LFW that sets the thresholds (rule T: 0.001)")
    ap.add_argument("--recognition-summary", type=Path,
                    default=Path("results/recognition/eval/summary.json"))
    ap.add_argument("--data", type=Path, default=None, help="default: data/redteam")
    ap.add_argument("--runs", type=Path, default=None, help="default: results/redteam")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    from faceguard.redteam.attack.evaluate import jpeg
    from faceguard.redteam.eval.runs import new_run, write_json
    from faceguard.redteam.target.faceguard import FaceGuardTarget, LegacyTarget, SharedFrontEnd
    from faceguard.redteam.target.faces import EyeLandmarks
    from faceguard.stages.liveness import LivenessStage

    data = args.data or config.data_dir()
    runs = args.runs or config.results_dir()
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    thresholds = thresholds_from(args.recognition_summary, args.far)
    missing = [m for m in names if m != "old" and m not in thresholds]
    if missing:
        raise SystemExit(f"no threshold for {missing} in {args.recognition_summary}")

    front = SharedFrontEnd(args.models_dir)
    targets: list[Target] = [
        LegacyTarget(threshold=LEGACY_THRESHOLD)
        if name == "old"
        else FaceGuardTarget(
            name, thresholds[name], front, models_dir=args.models_dir, threads=args.threads
        )
        for name in names
    ]
    print("enrolling the gallery")
    folders = [data / "gallery", data / "gallery_people"]
    galleries = {t.name: enrol(t, folders) for t in targets}
    stage = LivenessStage(models_dir=args.models_dir)
    eyes_of = EyeLandmarks()
    run = new_run("transfer", {k: str(v) for k, v in vars(args).items()})

    common = {"targets": targets, "galleries": galleries}
    rows: list[dict] = []
    for person, session in GENUINE:
        frames = [(f, t, jpeg(image, 95)) for f, t, image in load_session(data / "frames" / session)]
        rows += replay(frames, **common, liveness=StreamLiveness(front, stage), victim=None,
                       labels={"pattern": "", "tier": "genuine"}, true_id=person)
    for pattern in PATTERNS:
        attack, draw = painters(pattern, runs)
        clean = load_session(data / "frames" / pattern.session)
        placed = [(f, t, image, eyes_of.eyes(image)) for f, t, image in clean]
        for tier in TIERS:
            # A generator keeps one painted frame in memory; SharedFrontEnd compares by identity.
            painted = (
                (f, t, jpeg(draw[tier](image, eyes), 95))
                for f, t, image, eyes in placed
                if eyes is not None
            )
            rows += replay(painted, **common, liveness=StreamLiveness(front, stage),
                           labels={"pattern": pattern.name, "tier": tier},
                           victim=attack["victim"], true_id=attack["attacker_id"])
        print(f"replayed {pattern.name}")

    with open(run / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    results = summarise(rows, names)
    write_json(run / "summary.json", {
        "far": args.far,
        "thresholds": {t.name: t.threshold for t in targets},
        "gallery_identities": {k: len(v) for k, v in galleries.items()},
        "patterns": {p.name: {"run": p.run, "session": p.session} for p in PATTERNS},
        "results": results,
    })
    table = format_table(results)
    (run / "table.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    for model, out in results.items():
        print(model, {name: p["reading"] for name, p in out["patterns"].items()})
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
