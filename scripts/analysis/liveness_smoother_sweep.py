"""Can a different smoother setting fix the liveness failures? A sweep with held-out sessions.

Reads the per-frame results of `faceguard eval liveness` (frames.csv: p(live), box and gate per
frame), replays the smoother with other settings, and scores every setting with the same
one-second-window rules as the evaluation. No model runs, so it takes seconds.

    PYTHONPATH=src python scripts/analysis/liveness_smoother_sweep.py \
        results/liveness/replay/frames.csv

Two parts:

1. Pooled sweep: the best settings over all recordings, and whether any reaches every target.
2. Leave-one-session-out: for each full session, pick the setting that is best on the OTHER
   sessions, then score it on the held-out one. Tuning and scoring on the same recordings would
   only measure how well the setting memorises them; this part shows what would carry over.

The gate is replayed from the stored box with the stage's default limits, as in the evaluation.
"""

from __future__ import annotations

import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path

from faceguard.eval.liveness import FrameRecord, summarise
from faceguard.liveness import LivenessSmoother, face_size_status

WINDOWS = (0.6, 1.0, 1.5, 2.0, 3.0)
T_ON = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
T_OFF = (0.02, 0.05, 0.1, 0.2)
DEFAULT = (1.5, 0.20, 0.05)  # window_s, t_on, t_off of the shipped stage
FRAME_WIDTH = 640  # the recordings are 640 x 480


def load_clips(path: Path) -> dict[tuple[str, str, str], list[dict[str, str]]]:
    clips: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            clips[(row["session"], row["scenario"], row["label"])].append(row)
    for clip in clips.values():
        clip.sort(key=lambda r: float(r["t"]))
    return dict(clips)


def replay(
    clip: list[dict[str, str]], window: float, t_on: float, t_off: float
) -> list[FrameRecord]:
    smoother = LivenessSmoother(window_s=window, t_on=t_on, t_off=t_off)
    records = []
    for row in clip:
        t = float(row["t"])
        p = float(row["p_live"]) if row["p_live"] else None
        gate = None
        if p is None:
            smoother.update(t, None, None)
            state = "No face"
        else:
            box = [int(row[f"face_{k}"]) for k in "xywh"]
            gate = face_size_status(box, FRAME_WIDTH, 0.22, 0.70).value
            # a gated frame never reaches the smoother, as in the stage
            state = "Move closer" if gate != "ok" else smoother.update(t, p, box)[0].value
        records.append(
            FrameRecord(
                person=row["person"],
                session=row["session"],
                scenario=row["scenario"],
                label=row["label"],
                frame_idx=int(row["frame_idx"]),
                t=t,
                state=state,
                p_live=p,
                gate=gate,
            )
        )
    return records


def evaluate(clips, params, sessions=None) -> dict:
    records = []
    for (session, _scenario, _label), clip in clips.items():
        if sessions is None or session in sessions:
            records += replay(clip, *params)
    return summarise(records)


def margin(summary: dict) -> float:
    """Worst scenario's distance to its target (negative = some scenario misses)."""
    return min(s["window_score"] - s["target"] for s in summary["scenarios"].values())


def scores(summary: dict) -> str:
    return "  ".join(
        f"{n.split('_', 1)[1]}={s['window_score']:.2f}" for n, s in summary["scenarios"].items()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frames_csv", type=Path)
    args = parser.parse_args()
    clips = load_clips(args.frames_csv)
    sessions = sorted({k[0] for k in clips})
    full = [s for s in sessions if len({k[1] for k in clips if k[0] == s}) == 5]
    grid = [(w, on, off) for w, on, off in itertools.product(WINDOWS, T_ON, T_OFF) if off <= on]

    print(f"{len(grid)} settings, {len(sessions)} sessions ({len(full)} with all five scenarios)\n")
    print("1. pooled sweep (all sessions); margin = worst scenario minus its target")
    print(
        f"   shipped {DEFAULT}: margin {margin(evaluate(clips, DEFAULT)):+.3f}  "
        f"{scores(evaluate(clips, DEFAULT))}"
    )
    ranked = sorted(grid, key=lambda g: -margin(evaluate(clips, g)))
    for g in ranked[:5]:
        sm = evaluate(clips, g)
        print(f"   best {g}: margin {margin(sm):+.3f}  {scores(sm)}")
    reach = [g for g in grid if margin(evaluate(clips, g)) >= 0]
    print(f"   settings that reach every target: {len(reach)} of {len(grid)}\n")

    print("2. leave-one-session-out (setting chosen on the other sessions, scored on the held-out)")
    for held in full:
        train = set(sessions) - {held}
        best = max(grid, key=lambda g: (margin(evaluate(clips, g, train)), -g[0]))
        print(f"   held out {held}: chosen {best}")
        print(f"      shipped setting: {scores(evaluate(clips, DEFAULT, {held}))}")
        print(f"      chosen setting : {scores(evaluate(clips, best, {held}))}")


if __name__ == "__main__":
    main()
