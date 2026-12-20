"""Stop the runbook if a model misses its expected score: the 'sanity gate' of Phase 3.

python scripts/train/check_gate.py results/p1_gate/summary.json p1 lfw 0.997
"""

import json
import sys


def main(path: str, model: str, benchmark: str, minimum: str) -> int:
    with open(path) as handle:
        summary = json.load(handle)
    try:
        score = summary["models"][model]["benchmarks"][benchmark]["accuracy"]
    except KeyError:
        print(f"no {benchmark} score for {model} in {path}")
        return 2
    ok = score >= float(minimum)
    print(
        f"{model} on {benchmark}: {100 * score:.2f}% (need {100 * float(minimum):.2f}%) -> "
        f"{'PASS' if ok else 'FAIL: the benchmark files or the loader are wrong'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
