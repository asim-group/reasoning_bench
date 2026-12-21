"""Measure tray-estimate errors offline on two frozen direct-joint Astra runs.

Usage: python -m tools.audit_tray_estimate [--trials docs/research/trials] [--out FILE]

The estimate uses the rounded public packet. Only this offline comparison sees
the simulated tray pose and velocity. No images, inference or corrective actions
are involved. Errors measure fidelity to this simulation only.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from marble_maze import gate_start

from reasoning_bench.protocol import MARBLE, make_trial
from reasoning_bench.report import read_run
from reasoning_bench.robot_tools import describe, estimate_tray
from tools.check_turnstile import packet


def measure(t, logged):
    public = describe({"task": MARBLE, "track": "servo", **packet(t)})
    public["robot"]["name"] = t.robot
    if logged is not None:
        if any(value != logged[key] for key, value in public.items()):
            raise ValueError(f"Different public readings at tick {t.steps}")
        public = logged
    estimate = estimate_tray(public)
    xy = t.data.qpos[:2] * 1000
    vxy = t.data.qvel[:2] * 1000
    midpoint = public["robot"]["midpoint_mm"][:2]
    return {
        "tick": t.steps,
        "decision": logged is not None,
        "midpoint_mm": midpoint,
        "estimate": estimate,
        "actual_xy_mm": xy.round(5).tolist(),
        "actual_vxy_mm_s": vxy.round(5).tolist(),
        "midpoint_error_mm": round(float(np.linalg.norm(midpoint - xy)), 6),
        "position_error_mm": round(float(np.linalg.norm(estimate["xy_mm"] - xy)), 6),
        "velocity_error_mm_s": round(float(np.linalg.norm(estimate["vxy_mm_s"] - vxy)), 6),
    }


def replay(folder):
    meta, rows, cases = read_run(folder)
    if not (
        meta["task"] == MARBLE
        and meta["track"] == "servo"
        and meta["maze"] == "escapement"
        and meta["camera_only"]
        and meta["wrist_sensors"]
        and meta["start_at_gate"]
        and meta["union_deck"]
    ):
        raise ValueError(f"Unexpected protocol in {folder.name}")
    calls = [json.loads(line) for line in (folder / "decisions.jsonl").read_text().splitlines()]
    for case, row in zip(cases, rows, strict=True):
        records = {
            event["step"]: event["request"]["measurements"]
            for event in calls
            if event["episode"] == case.id and event["status"] == "motion"
        }
        trial = make_trial(
            "servo",
            case.layout,
            task=MARBLE,
            robot=meta["robot"],
            arm=meta["arm"],
            camera_only=True,
            camera=meta["camera"],
            occlusion=meta["occlusion"],
            union_deck=True,
            wrist_sensors=True,
        )
        with closing(trial), patch.object(trial, "capture", lambda: None):
            if trial.scene_hash != row["scene_sha256"]:
                raise ValueError(f"Different scene for {case.id}")
            prefix = gate_start.approach(trial, case)
            if prefix != row["actions"][: trial.steps] or trial.steps not in records:
                raise ValueError(f"Different takeover for {case.id}")
            ticks = []
            for action in row["actions"][trial.steps :]:
                ticks.append(measure(trial, records.pop(trial.steps, None)))
                trial.step(action)
            if records or any(row[k] != v for k, v in trial.result().items()):
                raise ValueError(f"Different replay for {case.id}")
            yield (
                {
                    "run": folder.name,
                    "episode": case.id,
                    "outcome": row["reason"],
                    "ticks": len(ticks),
                    "decisions": [x for x in ticks if x["decision"]],
                },
                ticks,
            )


def summary(samples):
    result = {"n": len(samples)}
    for key in ("midpoint_error_mm", "position_error_mm", "velocity_error_mm_s"):
        values = np.asarray([s[key] for s in samples])
        result[key] = {
            "rms": round(float(np.sqrt(np.mean(values**2))), 5),
            "max": round(float(values.max()), 5),
        }
    return result


def audit(trials):
    episodes = []
    samples = []
    for tag in ("union-gate-astra-001", "union-gate-astra-002"):
        for episode, ticks in replay(trials / tag):
            episodes.append(episode)
            samples.extend(ticks)
    return {
        "note": "Frozen motor replay, pre-action planar errors. No agent saw the estimate.",
        "decision_ticks": summary([sample for sample in samples if sample["decision"]]),
        "all_post_takeover_ticks": summary(samples),
        "episodes": episodes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=Path("docs/research/trials"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = audit(args.trials)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
        report.pop("episodes")
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
