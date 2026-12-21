"""Reapply direct SO-101 increments on both members of a physical pair.

The motor interpolation, goal evaluation and velocity estimate stay at 1 kHz.
Refine only the mechanical integration and measure both stops on each trace.
There are no policy calls and no extension of the original action sequence.
"""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from reasoning_bench.protocol import MARBLE, make_trial
from reasoning_bench.report import read_run


def rerun(meta, case, recorded, actions, parts):
    with closing(
        make_trial(
            "servo",
            case.layout,
            task=MARBLE,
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
        t.model.opt.timestep /= parts
        advance = t._integrate

        def mechanics():
            for _ in range(parts):
                advance()

        with patch.object(t, "_integrate", mechanics):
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
                "goal_error_mm",
                "peak_handle_force_n",
                "peak_handle_moment_nm",
            )
        }


def audit(folder):
    folder = Path(folder)
    meta, rows, cases = read_run(folder)
    if (
        meta["task"] != MARBLE
        or meta["track"] != "servo"
        or not (meta.get("ball") == "paired" or meta.get("maze") in ("turnstile", "escapement"))
    ):
        raise ValueError("Choose a paired inertia or passive gate servo run")
    trials = []
    for case, recorded in zip(cases, rows, strict=True):
        for source in rows:
            if source["seed"] != case.seed:
                continue
            results = {
                str(1000 // parts): rerun(meta, case, recorded, source["actions"], parts)
                for parts in (1, 2)
            }
            if source["id"] == case.id and any(
                recorded[k] != v for k, v in results["1000"].items()
            ):
                raise ValueError(f"Nominal replay differs for {case.id}")
            trials.append({"source": source["id"], "target": case.id, "step_us": results})
    return {
        "scope": "Frozen increments with no extra commands. The controller and scoring clock stay at 1 kHz. Only the physics integration is refined.",
        "episodes_sha256": hashlib.sha256((folder / "episodes.jsonl").read_bytes()).hexdigest(),
        "trials": trials,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report = audit(args.folder)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
