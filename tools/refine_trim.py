"""Refine the integration step of an existing Inertial Trim action record offline."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from lab.experiment import dump, run
from lab.inertial_trim import build, result


def refine(args):
    trial, dt, substeps = args
    if (
        trial["task"] != "inertial-trim"
        or trial["step_ms"] != 2
        or trial["integration_ms"] not in (0.25, 0.5)
    ):
        raise ValueError("Expected a recorded 0.25 or 0.5 ms Inertial Trim episode")
    design = build(trial["task"], trial["seed"], trial["level"])
    design.substeps = substeps
    # Hold the 100 Hz motor trajectory fixed. Only the numerical integration changes.
    with patch("lab.experiment.build", return_value=design):
        row = run(
            trial["task"],
            trial["seed"],
            trial["level"],
            model="replay",
            interface=trial["interface"],
            rgb=False,
            actions=[s["action"] for s in trial["trajectory"]],
            dt=dt,
        )
    if row["integration_ms"] == trial["integration_ms"]:
        for field in ("trajectory", "rail_trace", "physics", "support_loads", "scene", "success"):
            if row[field] != trial[field]:
                raise ValueError(f"Nominal replay differs in {field}")
    return {
        "integration_ms": row["integration_ms"],
        "success": row["success"],
        "outcome": row["reason"],
        "bearing": result(row),
        "rail": row["rail_trace"],
        "physics": row["physics"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    trial = json.loads(args.episode.read_bytes())
    steps = [(0.002, 4), (0.002, 8), (0.001, 8), (0.001, 16)]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(refine, [(trial, dt, n) for dt, n in steps]))
    dump(
        args.out,
        {
            "scope": "Fixed commands at four integration steps. No model re-query.",
            "seed": trial["seed"],
            "recorded_ms": trial["integration_ms"],
            "step_sensitive": len({r["success"] for r in rows}) > 1,
            "replays": rows,
        },
    )
