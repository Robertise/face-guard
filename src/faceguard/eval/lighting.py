"""How much does fixing the light help recognition?

Faces from LFW are aligned with our front-end, made too dark or too bright with known exposure
changes (:mod:`faceguard.lighting.degrade`), optionally corrected by a method, and then matched in
pairs by a recognizer. The operating threshold is fixed on the *clean* pairs and never changed, as
it would be in a deployed system, so a method is judged on how many pairs it gets right at that
threshold, plus how well it separates same from different people (AUC).

The correction is applied the way the pipeline applies it: only when the lighting gate calls the
crop dark or bright. The "clean" row therefore shows what a method costs on well-lit faces (the
gate sometimes fires by mistake).

This measures recognition from an *aligned crop onwards*. In real darkness the face detector may
fail first; that part is outside this test and is said so in the report.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from faceguard.eval import verification as ver
from faceguard.eval.recognition import EvalError, LfwData
from faceguard.lighting import CONDITIONS, METHODS, Thresholds, classify, degrade, measure
from faceguard.recognition.embedders import Embedder, embed_images

Method = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, slots=True)
class PairSet:
    """The pairs used, as indices into the crop array."""

    a: np.ndarray
    b: np.ndarray
    same: np.ndarray

    @property
    def images(self) -> np.ndarray:
        return np.unique(np.concatenate([self.a, self.b]))


def select_pairs(lfw: LfwData, ok: np.ndarray, count: int, seed: int = 0) -> PairSet:
    """``count`` pairs, half the same person and half different, where both photos had a face."""
    usable = ok[lfw.pairs[:, 0]] & ok[lfw.pairs[:, 1]]
    rng = np.random.default_rng(seed)
    chosen = []
    for want in (True, False):
        pool = np.nonzero(usable & (lfw.same == want))[0]
        if len(pool) < count // 2:
            raise EvalError(f"only {len(pool)} usable pairs with same={want}, need {count // 2}")
        chosen.append(rng.choice(pool, size=count // 2, replace=False))
    index = np.sort(np.concatenate(chosen))
    return PairSet(lfw.pairs[index, 0], lfw.pairs[index, 1], lfw.same[index])


def _scores(embedder: Embedder, images: dict[int, np.ndarray], pairs: PairSet, flip: bool):
    keys = sorted(images)
    emb = embed_images(embedder, [images[k] for k in keys], flip=flip)
    row = {k: i for i, k in enumerate(keys)}
    return np.array(
        [float(emb[row[a]] @ emb[row[b]]) for a, b in zip(pairs.a, pairs.b, strict=True)]
    )


def _summary(sims: np.ndarray, pairs: PairSet, threshold: float) -> dict:
    return {
        "accuracy": float(((sims >= threshold) == pairs.same).mean()),
        "auc": ver.auc(sims[pairs.same], sims[~pairs.same]),
        "mean_same": float(sims[pairs.same].mean()),
        "mean_different": float(sims[~pairs.same].mean()),
    }


def evaluate_lighting(
    embedder: Embedder,
    crops: np.ndarray,
    pairs: PairSet,
    methods: dict[str, Method],
    conditions: tuple[tuple[str, float], ...] = CONDITIONS,
    thresholds: Thresholds | None = None,
    flip: bool = False,
    seed: int = 0,
) -> dict:
    """Accuracy and AUC for every (condition, method), with the threshold fixed on clean pairs."""
    thresholds = thresholds or Thresholds()
    clean = {int(i): crops[i] for i in pairs.images}
    clean_sims = _scores(embedder, clean, pairs, flip)
    threshold = ver._best_threshold(clean_sims, pairs.same)  # noqa: SLF001

    results: dict = {
        "pairs": int(len(pairs.same)),
        "images": int(len(clean)),
        "threshold": float(threshold),
        "conditions": {},
    }
    for cond_name, gain in (("clean", 1.0), *conditions):
        rng = np.random.default_rng(seed)  # the same grain for every method
        bad = {k: (v if gain == 1.0 else degrade(v, gain, rng)) for k, v in clean.items()}
        kinds = {k: classify(measure(v), thresholds) for k, v in bad.items()}
        triggered = float(np.mean([kind != "normal" for kind in kinds.values()]))
        row: dict = {"gain": gain, "gate_triggered": triggered, "methods": {}}
        for name, method in (("none", None), *methods.items()):
            if method is None:
                fixed = bad
            else:
                fixed = {k: (method(v) if kinds[k] != "normal" else v) for k, v in bad.items()}
            sims = (
                clean_sims
                if (name == "none" and gain == 1.0)
                else _scores(embedder, fixed, pairs, flip)
            )
            row["methods"][name] = _summary(sims, pairs, threshold)
        results["conditions"][cond_name] = row
    return results


def pick_method(results: dict, tolerance: float = 0.005) -> dict:
    """The fixed rule for the shipped method.

    A method qualifies when it costs at most ``tolerance`` accuracy on clean faces. Among those,
    the one with the best mean accuracy over all dark and bright conditions wins. If none beats
    "none" by at least one point, the answer is "none".
    """
    conditions = results["conditions"]
    clean = conditions["clean"]["methods"]
    bad = [c for name, c in conditions.items() if name != "clean"]
    names = list(clean)
    scores = {n: float(np.mean([c["methods"][n]["accuracy"] for c in bad])) for n in names}
    allowed = [n for n in names if clean[n]["accuracy"] >= clean["none"]["accuracy"] - tolerance]
    best = max(allowed, key=lambda n: scores[n])
    chosen = best if scores[best] >= scores["none"] + 0.01 else "none"
    return {"chosen": chosen, "mean_accuracy_on_bad_light": scores, "allowed": allowed}


def format_lighting_table(results: dict) -> str:
    conditions = results["conditions"]
    names = list(next(iter(conditions.values()))["methods"])
    head = "| condition | gain | gate fired | " + " | ".join(names) + " |"
    lines = [head, "|" + "---|" * (3 + len(names))]
    for cond, row in conditions.items():
        cells = [f"{row['methods'][n]['accuracy'] * 100:.1f}" for n in names]
        lines.append(
            f"| {cond} | {row['gain']:g} | {row['gate_triggered'] * 100:.0f}% | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines)


def classical_methods() -> dict[str, Method]:
    return dict(METHODS)
