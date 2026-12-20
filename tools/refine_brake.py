"""Refine every flagged Blind Brake sample in a fixed prefix of the sensitivity study."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from tools.continuous_lab import VERSION, sample


def refine(row):
    trial = sample(row["index"], refine=True)
    for k in ("nominal_scene", "commands_sha256", "status", "factors", "runs"):
        if row[k] != trial[k]:
            raise ValueError(f"Original pair {row['index']} changed in {k}")
    solves = [*trial["runs"], *trial["refinement"]]
    result = {
        "index": row["index"],
        "seed": row["seed"],
        "level": row["level"],
        "family": row["factors"]["family"],
        "commands_sha256": row["commands_sha256"],
        "held": [r["held"] for r in solves],
        "error_mm": [r["error_mm"] for r in solves],
        "initial_shift_mm": row["step_shift_mm"],
        "resolution": trial["resolution"],
    }
    if row["status"] == "invalid":
        result["invalid_reasons"] = [run["invalid"] for run in solves]
    return result


def _flipped(first, second):
    """Physics rejections have no score, so neither verdict can be missing."""
    return first is not None and second is not None and first != second


def audit(count, journal=None):
    if count < 1:
        raise ValueError("Select a positive number of pairs")
    with ProcessPoolExecutor(3) as pool:
        if journal is None:
            rows = list(pool.map(sample, range(count)))
        else:
            with journal.open() as stream:
                rows = [json.loads(line) for line in islice(stream, count) if line.endswith("\n")]
        if len(rows) != count or any(
            r["index"] != i or r["version"] != VERSION for i, r in enumerate(rows)
        ):
            raise ValueError("Expected a complete, sequential prefix of the current study")
        flagged = [r for r in rows if r["status"] == "step_sensitive"]
        invalid = [r for r in rows if r["status"] == "invalid"]
        refined = list(pool.map(refine, flagged))
        rejected = list(pool.map(refine, invalid))
    result = {
        "study": VERSION,
        "scope": "Fixed simulation stress cases. Only the flagged pairs are rerun at all four steps.",
        "pairs": count,
        "counts": dict(Counter(r["status"] for r in rows)),
        "families": dict(Counter(r["factors"]["family"] for r in rows)),
        "integration_ms": [0.5, 0.25, 0.125, 0.0625],
        "initial_flips": sum(_flipped(*r["held"][:2]) for r in refined),
        "finest_flips": sum(_flipped(*r["held"][2:]) for r in refined),
        "unresolved": sum(r["resolution"]["unresolved"] for r in refined),
        "refined": refined,
    }
    if rejected:
        # A None verdict is a physics rejection. Never count it as a flip.
        result["invalid_refinements"] = rejected
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument(
        "--journal",
        type=Path,
        help="Read completed coarse records instead of simulating those pairs again",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    result = audit(args.pairs, args.journal)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        print(json.dumps(result, allow_nan=False, indent=2), file=stream)
