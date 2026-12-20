"""Reproduce the two-step reference and idle checks without a model or GPU."""

import argparse
from pathlib import Path

from lab.audit import audit
from lab.catalog import TASKS
from lab.experiment import dump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--level", type=int, choices=(1, 2, 3))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Use a nonnegative seed")
    if args.out.exists():
        parser.error("Choose a new output file")
    reports = {}
    failed = False
    for task in [args.task] if args.task else TASKS:
        reports[task] = []
        for level in [args.level] if args.level else (1, 2, 3):
            report = audit(task, args.seed, level)
            reports[task].append(report)
            failed |= not report["passed"]
            print(task, level, report["failures"] or "pass", flush=True)
            dump(args.out, reports)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
