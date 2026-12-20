"""Extend an Astra bridge trial after its call limit, retaining the original motor budget."""

import argparse
from pathlib import Path

from lab.agents import ASTRA
from lab.cli import _read, _verify
from lab.experiment import run


def extend(episode, out, calls):
    row = _read(episode / "episode.json")
    if (
        row["model"] != ASTRA
        or row["task"] != "ballast-bridge"
        or row["interface"] != "servo"
        or row["reason"] != "call_limit"
        or row.get("feedback")
        or row["inspection"]
        or row["renderer"] != "cycles"
        or not row["rgb"]
        or not row["max_calls"] < calls <= 30
    ):
        raise ValueError(
            "Expected a limited Astra servo trial and a higher total of at most 30 calls"
        )
    _verify(episode.name, row, None)
    out.mkdir(parents=True, exist_ok=False)
    result = run(
        "ballast-bridge",
        row["seed"],
        row["level"],
        model=ASTRA,
        renderer="cycles",
        camera_only=row["camera_only"],
        interface="servo",
        folder=out,
        calls=calls,
        continue_from=row,
    )
    _verify(episode.name, result, None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--total-calls", type=int, required=True)
    args = parser.parse_args()
    result = extend(args.episode, args.out, args.total_calls)
    print(
        result["reason"], len(result["trajectory"]), "actions,", len(result["calls"]), "total calls"
    )
