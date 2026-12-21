"""Cross-replay the wrist commands of camera-only Runoff inertia pairs.

python -m tools.check_runoff_twins runs/visual --out runs/cross.json
"""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from marble_maze.control import LIFT, handles
from marble_maze.runoff import apertures

from reasoning_bench.protocol import MARBLE, make_trial, observation
from reasoning_bench.report import read_run


def readings(trial, meta):
    obs = observation(
        trial, meta["track"], meta["prompt"], trial.steps, None, True, task=MARBLE, camera_only=True
    )
    latest = obs.pop("rgb")
    obs.pop("rgb_history")
    if set(obs) & {"marble", "ball", "construction", "paired_ball"}:
        raise ValueError("Unexpected object state")
    return latest, obs


def result(t, layout):
    row = t.result()
    summary = {k: row[k] for k in ("reason", "steps", "goal_error_mm", "dwell_ms")}
    if t.reason == "fell_through":
        x, y, z = t.local
        summary["inside_cut"] = bool(
            z < -0.003
            and any(a <= x <= c and b <= y <= d for a, b, c, d in apertures(layout.runoff))
        )
    return summary


def compare(meta, case, sources):
    """Only compare sensor channels while both observed action histories agree."""
    layout = case.layout
    modes = ("solid", "shell")
    traces = {kind: sources[kind]["actions"] for kind in modes}
    shared = min(map(len, traces.values()))
    first = next((k for k in range(shared) if traces["solid"][k] != traces["shell"][k]), None)
    prefix = {"action": first, "rgb": None, "robot": None}
    with ExitStack() as stack:
        trials = {}
        for kind in modes:
            t = make_trial(
                meta["track"],
                layout,
                task=MARBLE,
                robot=meta["robot"],
                arm=meta["arm"],
                occlusion=meta["occlusion"],
                camera_only=True,
                lighting=meta.get("lighting"),
                camera=meta.get("camera"),
                renderer=meta.get("renderer"),
                support=meta.get("support"),
                wrist_sensors=meta.get("wrist_sensors", False),
                ball=kind,
            )
            stack.callback(t.close)
            if t.scene_hash != sources[kind]["scene_sha256"]:
                raise ValueError("Changed source scene")
            trials[kind] = t
        a, b = trials.values()
        for tick in range((shared if first is None else first) + 1):
            if a.done or b.done:
                break
            im, x = readings(a, meta)
            other, y = readings(b, meta)
            if prefix["rgb"] is None and not np.array_equal(im, other):
                prefix["rgb"] = tick
            if prefix["robot"] is None and x != y:
                prefix["robot"] = tick
            if tick == 0:
                if x != y or prefix["rgb"] == 0:
                    raise ValueError(f"Different reset measurements on {case.seed}")
                digest = hashlib.sha256(im.tobytes()).hexdigest()
            if tick == shared or tick == first:
                break
            for t in (a, b):
                t.step(traces["solid"][tick])
        rows = []
        for kind, other in (("solid", "shell"), ("shell", "solid")):
            t = trials[kind]
            for command in traces[other][t.steps :]:
                if t.done:
                    break
                t.step(command)
            direct = result(t, layout)
            servo = meta["track"] == "servo"
            if t.lifted:
                for _ in range(40):
                    if t.done:
                        break
                    t.step([0.0] * 12 if servo else handles(LIFT))
            rows.append(
                {
                    "target": kind,
                    "source": sources[other]["id"],
                    "original": sources[other]["reason"],
                    "crossed": direct,
                    ("after_hold" if servo else "after_level"): result(t, layout),
                }
            )
        return {
            "seed": case.seed,
            "reset_rgb_sha256": digest,
            "first_difference_step": prefix,
            "traces": rows,
        }


def audit(path):
    meta, rows, cases = read_run(path)
    if meta.get("ball") != "paired" or not meta.get("camera_only"):
        raise ValueError("Use a camera-only --ball paired run")
    groups = {}
    for case, row in zip(cases, rows, strict=True):
        groups.setdefault(case.seed, {})[case.paired_ball] = row
    checks = [compare(meta, c, groups[c.seed]) for c in cases if c.variant == "A"]
    servo = meta["track"] == "servo"
    return {
        "scope": (
            "Offline fixed 20 Hz motor increments on the other construction. Identical route and exterior. Extra hold of final motor targets up to 2 s if lifted. No new scores."
            if servo
            else "Offline fixed 20 Hz wrist commands on the other construction. Identical route and exterior. Extra level hold up to 2 s if lifted. No new scores."
        ),
        "source_sha256": hashlib.sha256((path / "episodes.jsonl").read_bytes()).hexdigest(),
        "step_origin": "Zero at reset. Compare RGB and public non-image readings through the last common action. Null means no observed difference before the histories separate.",
        "counts": {
            k: dict(Counter(r[k]["reason"] for pair in checks for r in pair["traces"]))
            for k in ("crossed", "after_hold" if servo else "after_level")
        },
        "pairs": checks,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new file")
    data = audit(args.folder)
    with args.out.open("x") as stream:
        print(json.dumps(data, allow_nan=False, indent=2), file=stream)
    print(data["counts"])
