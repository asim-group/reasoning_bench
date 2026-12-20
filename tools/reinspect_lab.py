"""Reassess the recorded motion with more cameras, without requesting new actions."""

import argparse
import json
from pathlib import Path

from lab.agents import ASTRA
from lab.audit import audit
from lab.cli import _verify
from lab.cycle import review
from lab.experiment import dump


def inspect(source, dest, reviewer=ASTRA, *, studio=False, blender="blender"):
    row = json.loads((source / "episode.json").read_text())
    _verify(source.name, row, None)
    if not row["success"]:
        raise ValueError("A failed task cannot be promoted by a visual review")
    dest.mkdir(parents=True, exist_ok=False)
    result = audit(
        row["task"],
        row["seed"],
        row["level"],
        dest,
        actions=[step["action"] for step in row["trajectory"]],
        interface=row["interface"],
        blueprint=row.get("blueprint"),
        replay_completion=row.get("completion", "release"),
        render=True,
        inspection=True,
    )
    if not result["passed"]:
        raise ValueError(f"Physical audit failed. See {dest / 'audit.json'}")
    if studio:
        from lab_studio_review import render

        render(source, dest / "studio.png", blender=blender)
    verdict = review(reviewer, dest, result)
    dump(dest / "verdict.json", verdict)
    return verdict


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reviewer", default=ASTRA)
    cli.add_argument("--studio", action="store_true")
    cli.add_argument("--blender", default="blender")
    args = cli.parse_args()
    verdict = inspect(
        args.source, args.out, args.reviewer, studio=args.studio, blender=args.blender
    )
    print(json.dumps(verdict))
    return int(verdict["verdict"] != "pass" or min(verdict["physics"], verdict["visual"]) < 4)


if __name__ == "__main__":
    raise SystemExit(main())
