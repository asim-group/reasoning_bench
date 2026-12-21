"""Replay comparator approaches up to the first pad interruption at two step sizes.

python -m tools.check_force_stop docs/research/trials/comparator-astra-001 --out runs/force.json
"""

import argparse
import hashlib
import json
from pathlib import Path

from lab.cli import _logs
from lab.comparator import covered

from tools.check_pad_monitor import replay


def prefix(seed, ms, actions, monitor):
    row = replay(seed, ms, actions, monitor)
    for n, step in enumerate(row["trajectory"], 1):
        if step["after"]["pads"]["interruption"]:
            # Recreate a standalone prefix so later actions cannot affect peak or settle.
            if n < len(row["trajectory"]):
                row = replay(seed, ms, actions[:n], monitor)
            break
    pads = row["final"]["pads"]
    return {
        "commands": len(row["trajectory"]),
        "end": row["reason"],
        "interruption": pads["interruption"],
        "peak_n": row["physics"]["peak_hand_force_n"],
        "seconds": row["physics"]["seconds"],
        "min_z_after_mm": pads["min_xyz_mm"][2],
    }


def audit(folder):
    records = []
    for case, source in sorted(_logs(folder).items()):
        seed = source["seed"]
        if not (
            source["task"] == "spring-latch"
            and covered(seed, source["level"])
            and source["interface"] == "servo"
            and source["pad_monitor"] == "guard"
        ):
            raise ValueError(f"Expected a guarded direct comparator trial at {case}")
        actions = [item["action"] for item in source["trajectory"]]
        for ms in (2, 1):
            guard = prefix(seed, ms, actions, "guard")
            if (
                ms == 2
                and not guard["interruption"]
                and (
                    source["reason"] != guard["end"]
                    or guard["peak_n"] != source["physics"]["peak_hand_force_n"]
                )
            ):
                raise ValueError(f"Original trial did not replay at {case}")
            records.append(
                {
                    "seed": seed,
                    "step_ms": ms,
                    "actions_sha256": hashlib.sha256(json.dumps(actions).encode()).hexdigest(),
                    "guard": guard,
                    "force": prefix(seed, ms, actions, "force"),
                }
            )
    return {
        "scope": "Fixed commands. Each run ends after the first interruption and settling, failure, success or exhaustion. No retries or new model calls.",
        "trials": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.folder)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
