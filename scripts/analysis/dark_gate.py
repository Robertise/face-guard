"""Do strangers match each other in the dark, and does the brightness gate stop it?

LFW faces are made darker with known exposures. A "gallery" photo at one exposure is compared with a
"probe" photo of the other person at another, at the threshold the app ships. Every combination of
exposures is scored, with and without the gate the lighting stage applies (``Thresholds.enrol_p95``
for the gallery photo, ``Thresholds.refuse_p95`` for the probe).

The gate's two limits were chosen on these same pairs, and the darkness is simulated, so read the
result as "the gate closes the hole we found", not as a rate to expect in the field.

    python scripts/analysis/dark_gate.py --model r1 --threshold 0.48
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from faceguard.eval.lighting import select_pairs
from faceguard.eval.recognition import compute_crops, default_aligner, load_lfw
from faceguard.lighting import Thresholds, can_enrol, degrade, measure, too_dark
from faceguard.recognition.embedders import OnnxEmbedder, embed_images
from faceguard.stages.recognition import model_path

GAINS = (1.0, 0.5, 0.3, 0.2, 0.15, 0.12, 0.08, 0.05)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="r1")
    ap.add_argument("--threshold", type=float, default=0.48)
    ap.add_argument("--lfw", type=Path, default=Path("data/public/lfw/lfw_home"))
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--crops", type=Path, help="lfw_crops.npz kept by an earlier evaluation")
    ap.add_argument("--out", type=Path, default=Path("results/lighting/dark_gate"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    lfw = load_lfw(args.lfw)
    if args.crops:
        with np.load(args.crops) as saved:
            crops, ok = saved["crops"], saved["ok"]
    else:
        align, close = default_aligner()
        crops, ok = compute_crops(lfw, align)
        close()
    pairs = select_pairs(lfw, ok, args.pairs)
    row = {k: i for i, k in enumerate(pairs.images)}
    a = np.array([row[k] for k in pairs.a])
    b = np.array([row[k] for k in pairs.b])
    embedder = OnnxEmbedder(model_path(args.model), threads=args.threads)

    vectors, enrol, usable = {}, {}, {}
    for gain in GAINS:
        rng = np.random.default_rng(0)
        images = [crops[k] if gain == 1.0 else degrade(crops[k], gain, rng) for k in pairs.images]
        stats = [measure(image) for image in images]
        enrol[gain] = np.array([can_enrol(s) for s in stats])
        usable[gain] = np.array([not too_dark(s) for s in stats])
        vectors[gain] = embed_images(embedder, images, flip=False)

    limits = Thresholds()
    out: dict = {
        "model": args.model, "threshold": args.threshold, "pairs": args.pairs,
        "refuse_p95": limits.refuse_p95, "enrol_p95": limits.enrol_p95,
        "normal_photos_refused": {
            "to_enrol": float(1 - enrol[1.0].mean()), "to_recognise": float(1 - usable[1.0].mean()),
        },
        "same_light": {},
    }  # fmt: skip
    total = {"no_gate": [0, 0], "gate": [0, 0]}
    for g in GAINS:
        for p in GAINS:
            hit = (vectors[g][a] * vectors[p][b]).sum(axis=1) >= args.threshold
            passed = enrol[g][a] & usable[p][b]
            for name, keep in (("no_gate", ~pairs.same), ("gate", ~pairs.same & passed)):
                total[name][0] += int((hit & keep).sum())
                total[name][1] += int(keep.sum())
            if g == p:
                out["same_light"][str(g)] = {
                    "strangers_accepted": float(hit[~pairs.same].mean()),
                    "same_person_accepted": float(hit[pairs.same].mean()),
                    "strangers_accepted_with_gate": int((hit & passed & ~pairs.same).sum()),
                    "strangers_passing_gate": int((passed & ~pairs.same).sum()),
                }
    out["all_combinations"] = {
        k: {"strangers_accepted": v[0], "stranger_pairs": v[1]} for k, v in total.items()
    }

    lines = [
        "| light (1 = normal) | strangers accepted | same person accepted | strangers, with gate |",
        "|---|---|---|---|",
    ]
    for gain, r in out["same_light"].items():
        lines.append(
            f"| {gain} | {100 * r['strangers_accepted']:.1f}% "
            f"| {100 * r['same_person_accepted']:.1f}% "
            f"| {r['strangers_accepted_with_gate']} of {r['strangers_passing_gate']} |"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (args.out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps(out["all_combinations"]), json.dumps(out["normal_photos_refused"]))


if __name__ == "__main__":
    main()
