"""Replay held and swapped joint commands on matched Ballast Bridge pairs offline."""

import argparse
from pathlib import Path

from lab.cli import _logs
from lab.experiment import dump, run


def compare(folder):
    rows = {r["seed"]: r for r in _logs(folder).values()}
    if not rows or any(seed ^ 1 not in rows for seed in rows):
        raise ValueError("Supply complete adjacent seed pairs")
    results = []
    for seed, row in sorted(rows.items()):
        twin = rows[seed ^ 1]
        fields = (
            "task",
            "prompt",
            "level",
            "initial",
            "model",
            "interface",
            "max_calls",
            "renderer",
            "rgb",
            "camera_only",
            "sensor_profile",
        )
        if (
            row["task"] != "ballast-bridge"
            or row["interface"] not in ("servo", "joints")
            or any(twin.get(f) != row.get(f) for f in fields)
        ):
            raise ValueError("Mismatched initial conditions or policy")
        if row["rgb"] and (
            not row["calls"][0].get("image_sha256")
            or row["calls"][0]["image_sha256"] != twin["calls"][0].get("image_sha256")
        ):
            raise ValueError("Different initial camera evidence")
        actions = [item["action"] for item in row["trajectory"]]
        trials = []
        for dest in (seed, seed ^ 1):
            for dt in (0.002, 0.001):
                result = run(
                    "ballast-bridge",
                    dest,
                    row["level"],
                    model="replay",
                    interface=row["interface"],
                    actions=actions,
                    rgb=False,
                    dt=dt,
                )
                if (
                    dest == seed
                    and dt == 0.002
                    and any(
                        result[field] != row[field]
                        for field in ("success", "scene", "pad_history", "final")
                    )
                ):
                    raise ValueError("Recorded commands did not reproduce")
                p = result["physics"]
                loads = result["support_loads"]
                valid = not (
                    p["warnings"]
                    or p["external"]
                    or result["reason"] == "invalid_physics"
                    or p["peak_speed_ratio"] > 1
                    or p["penetration_mm"] > 2
                )
                trials.append(
                    {
                        "destination": dest,
                        "integration_ms": result["integration_ms"],
                        "success": valid and result["success"],
                        "valid": valid,
                        "outcome": result["reason"],
                        "penetration_mm": p["penetration_mm"],
                        "on_beam_n": {
                            c["support"]: c["force_n"]
                            for c in loads["vertical_contacts_n"]
                            if c["part"] == "beam"
                        },
                    }
                )
        results.append({"source": seed, "commands": len(actions), "replays": trials})
    return {
        "episodes": len(rows),
        "passed_at_both_steps": {
            mode: sum(
                all(t["success"] for t in r["replays"] if t["destination"] == (r["source"] ^ mask))
                for r in results
            )
            for mode, mask in (("matched", 0), ("swapped", 1))
        },
        "rows": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    result = compare(args.folder)
    dump(args.out, result)
    print(result["passed_at_both_steps"])
