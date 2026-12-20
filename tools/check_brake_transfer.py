"""Replay each recorded action sequence on every matched Blind Brake condition."""

import argparse
import json
from pathlib import Path

from lab.cli import _logs
from lab.experiment import dump, run


def cross_replay(folder):
    rows = sorted(_logs(folder).values(), key=lambda row: row["seed"])
    seeds = [r["seed"] for r in rows]
    if seeds not in ([8, 9, 10, 11], [12, 13, 14, 15]):
        raise ValueError("Select exactly one original level 3 transfer group")
    first = rows[0]
    fields = (
        "prompt",
        "initial",
        "model",
        "interface",
        "rgb",
        "camera_only",
        "renderer",
        "integration_ms",
    )
    for r in rows:
        if (
            r["task"] != "blind-brake"
            or r["level"] != 3
            or r["interface"] == "hybrid"
            or any(r.get(f) != first.get(f) for f in fields)
        ):
            raise ValueError("The four trials must share one initial observation and interface")
        if r["rgb"] and (r["calls"][0]["image_sha256"] != first["calls"][0]["image_sha256"]):
            raise ValueError("The initial policy images differ")
    result = {"source_seeds": seeds, "destination_seeds": seeds, "steps": []}
    for dt in (0.002, 0.001):
        success = []
        endpoints = []
        for r in rows:
            commands = [s["action"] for s in r["trajectory"]]
            replayed = [
                run(
                    "blind-brake",
                    seed,
                    3,
                    actions=commands,
                    dt=dt,
                    replay_integration_ms=r["integration_ms"] * (dt / 0.002),
                    interface=r["interface"],
                    model="frozen",
                    rgb=False,
                )
                for seed in seeds
            ]
            observed = replayed[seeds.index(r["seed"])]
            if dt == 0.002 and (
                observed["success"] != r["success"] or observed["scene"] != r["scene"]
            ):
                raise ValueError("Recorded episode does not reproduce")
            for trial in replayed:
                p = trial["physics"]
                if (
                    p["warnings"]
                    or p["external"]
                    or trial["reason"] == "invalid_physics"
                    or p["penetration_mm"] > 2
                    or p["peak_speed_ratio"] > 1
                ):
                    raise ValueError("Invalid physical replay")
            success.append([t["success"] for t in replayed])
            endpoints.append([t["final"]["measurements"]["front_blue_mm"] for t in replayed])
        result["steps"].append(
            {
                "integration_ms": observed["integration_ms"],
                "success": success,
                "landing_xy_mm": endpoints,
                "matched_successes": sum(line[i] for i, line in enumerate(success)),
                "best_frozen_successes": max(map(sum, success)),
                "swapped_twin_successes": sum(line[i ^ 1] for i, line in enumerate(success)),
            }
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new output file")
    result = cross_replay(args.folder)
    dump(args.out, result)
    print(json.dumps(result, allow_nan=False))
