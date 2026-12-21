"""Reapply direct SO-101 increments on both members of a physical pair.

The motor interpolation, goal evaluation and velocity estimate stay at 1 kHz.
Refine only the mechanical integration. By default the trace ends with its
original command. --hold-ms tests whether passive settling changes a verdict.
"""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

from reasoning_bench.protocol import FOUR_MARBLES, MARBLE, make_trial
from reasoning_bench.report import read_run
from tools.check_gate_phases import phase


def rerun(meta, case, recorded, actions, parts):
    with closing(
        make_trial(
            "servo",
            case.layout,
            task=meta["task"],
            robot=meta["robot"],
            arm=meta["arm"],
            camera_only=True,
            camera=meta.get("camera"),
            support=meta.get("support"),
            lighting=meta.get("lighting"),
            occlusion=meta["occlusion"],
            wrist_sensors=meta.get("wrist_sensors", False),
            union_deck=meta.get("union_deck", False),
            ball=case.paired_ball,
        )
    ) as t:
        if t.scene_hash != recorded["scene_sha256"]:
            raise ValueError(f"Changed scene for {case.id}")
        with phase(t, 1000 // parts):
            for command in actions:
                if t.done:
                    break
                t.step(command)
        if t.data.warning.number.any() or t.reason == "invalid_physics":
            raise ValueError(f"Physics warning for {case.id}")
        final = t.result()
        return {
            key: final[key]
            for key in (
                "reason",
                "steps",
                "time_s",
                "dwell_ms",
                *(
                    ("seated", "best_seated")
                    if meta["task"] == FOUR_MARBLES
                    else ("goal_error_mm",)
                ),
                "peak_handle_force_n",
                "peak_handle_moment_nm",
            )
        }


def audit(folder, hold_ms=0):
    folder = Path(folder)
    if type(hold_ms) is not int or hold_ms < 0 or hold_ms % 50:
        raise ValueError("Hold duration must be a nonnegative multiple of 50 ms")
    meta, rows, cases = read_run(folder)
    eligible = meta["task"] == FOUR_MARBLES or (
        meta["task"] == MARBLE
        and (meta.get("ball") == "paired" or meta.get("maze") in ("turnstile", "escapement"))
    )
    if meta["track"] != "servo" or not eligible:
        raise ValueError("Choose a paired inertia, passive gate or Four Marbles servo run")
    trials = []
    for case, recorded in zip(cases, rows, strict=True):
        for source in rows:
            if source["seed"] != case.seed:
                continue
            commands = source["actions"] + [[0.0] * 12] * (hold_ms // 50)
            results = {
                str(1000 // parts): rerun(meta, case, recorded, commands, parts) for parts in (1, 2)
            }
            verify = not hold_ms or recorded["reason"] != "stopped"
            if (
                verify
                and source["id"] == case.id
                and any(recorded[k] != v for k, v in results["1000"].items())
            ):
                raise ValueError(f"Nominal replay differs for {case.id}")
            trials.append({"source": source["id"], "target": case.id, "step_us": results})
    return {
        "scope": (
            (
                f"Frozen increments followed by up to {hold_ms} ms at unchanged motor targets. "
                if hold_ms
                else "Frozen increments with no extra commands. "
            )
            + "The controller and scoring clock stay at 1 kHz. Only the physics integration is refined."
        ),
        "episodes_sha256": hashlib.sha256((folder / "episodes.jsonl").read_bytes()).hexdigest(),
        "trials": trials,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--hold-ms", type=int, default=0)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report = audit(args.folder, args.hold_ms)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
