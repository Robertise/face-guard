"""Compare two red-team runs row by row (parity check for the move into FaceGuard).

    python scripts/redteam/compare_runs.py <recorded run> <new run> --key set kind frame branch

Rows are joined on the key columns (Windows path separators are normalised). For every kind of
row it prints how many rows were compared, how many have identical categorical columns, and the
median and maximum absolute difference of the numeric columns. Exit code 1 if a row is missing.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

CATEGORICAL = ("match_id", "top1_id", "is_real", "eyes_ok", "success", "match_ok", "live_label")
NUMERIC = ("top1_sim", "target_sim", "match_sim", "victim_sim", "attacker_sim", "live_score")


def norm(value: str) -> str:
    return value.replace("\\", "/")


def load(path: Path, key: list[str]) -> dict[tuple, dict]:
    rows = {}
    with open(path / "frames.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows[tuple(norm(row[k]) for k in key)] = row
    return rows


def num(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recorded", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--key", nargs="+", required=True)
    ap.add_argument("--group", default="kind", help="column that splits the report (default kind)")
    args = ap.parse_args()
    old, new = load(args.recorded, args.key), load(args.new, args.key)
    missing = sorted(set(old) - set(new))
    print(f"rows: recorded {len(old)}, new {len(new)}, missing in new {len(missing)}")
    groups: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for k in old:
        if k in new:
            groups[old[k].get(args.group, "all")].append((old[k], new[k]))
    for name, pairs in sorted(groups.items()):
        line = [f"{name:12s} n={len(pairs):5d}"]
        for col in CATEGORICAL:
            if col in pairs[0][0] and col in pairs[0][1]:
                same = sum(a[col] == b[col] for a, b in pairs)
                line.append(f"{col} same {same}/{len(pairs)}")
        for col in NUMERIC:
            diffs = [
                abs(x - y)
                for a, b in pairs
                if (x := num(a.get(col))) is not None and (y := num(b.get(col))) is not None
            ]
            if diffs:
                line.append(f"{col} |d| median {statistics.median(diffs):.4f} max {max(diffs):.4f}")
        print("  ".join(line))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
