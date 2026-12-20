"""Swap fixed joint commands across hidden ballast or Load Share targets offline."""

import argparse
from pathlib import Path

from lab.cli import _logs
from lab.experiment import BRIDGES, dump, run


def compare(folder, *, swap_goal=False):
    rows = {r["seed"]: r for r in _logs(folder).values()}

    def partner(seed):
        return ((seed - 4) ^ 4) + 4 if swap_goal else seed ^ 1

    if not rows or any(partner(seed) not in rows for seed in rows):
        raise ValueError("Supply matched seed pairs for the selected comparison")
    results = []
    for seed, row in sorted(rows.items()):
        twin = rows[partner(seed)]
        if swap_goal and (
            seed < 4
            or row["task"] != "load-share"
            or row["level"] != 3
            or twin["scene"] != row["scene"]
            or twin["prompt"] == row["prompt"]
        ):
            raise ValueError("Goal swaps require identical transfer rigs and different goals")
        fields = (
            "task",
            "scene" if swap_goal else "prompt",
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
            row["task"] not in BRIDGES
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
        for dest in (seed, partner(seed)):
            for dt in (0.002, 0.001):
                result = run(
                    row["task"],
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
                        for field in ("success", "scene", "prompt", "pad_history", "final")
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
        **({"changed": "goal"} if swap_goal else {}),
        "episodes": len(rows),
        "passed_at_both_steps": {
            mode: sum(
                all(
                    t["success"]
                    for t in r["replays"]
                    if t["destination"] == destination(r["source"])
                )
                for r in results
            )
            for mode, destination in (("matched", int), ("swapped", partner))
        },
        "rows": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--swap-goal",
        action="store_true",
        help="Hold the beam fixed and change its requested load fraction",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    result = compare(args.folder, swap_goal=args.swap_goal)
    dump(args.out, result)
    print(result["passed_at_both_steps"])
