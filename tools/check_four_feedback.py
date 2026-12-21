"""Recompute the image policy with finer physics and exchange paired RGB streams.

    python -m tools.check_four_feedback runs/four-inertia --out runs/feedback.json

The intervention uses independent controllers. Each shadow controller gets
all RGB frames from the twin, while retaining its own robot observations.
Stop comparing at the first differing action, before command histories differ.
"""

import argparse
import hashlib
import json
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

from examples.four_deflect import Policy as DeflectPolicy
from examples.four_perspective import Policy as PerspectivePolicy
from examples.four_servo import Policy
from examples.four_shallow import Policy as ShallowPolicy
from examples.four_stagger import Policy as InteriorPolicy
from examples.four_stagger import Unwedge
from reasoning_bench.protocol import FOUR_SERVO, make_trial, observation
from reasoning_bench.report import read_run
from tools.check_gate_feedback import digest
from tools.check_gate_phases import phase

POLICIES = {
    "four_servo.py:Policy": Policy,
    "four_stagger.py:Policy": InteriorPolicy,
    "four_stagger.py:Unwedge": Unwedge,
    "four_shallow.py:Policy": ShallowPolicy,
    "four_deflect.py:Policy": DeflectPolicy,
    "four_perspective.py:Policy": PerspectivePolicy,
}


def stream(stack, meta, case, row, step_us):
    t = stack.enter_context(
        closing(
            make_trial(
                "servo",
                case.layout,
                task=meta["task"],
                arm=meta["arm"],
                robot=meta["robot"],
                camera_only=True,
                camera=meta.get("camera"),
                union_deck=meta.get("union_deck", False),
                wrist_sensors=meta.get("wrist_sensors", False),
                ball=case.paired_ball,
            )
        )
    )
    if t.scene_hash != row["scene_sha256"]:
        raise ValueError(f"Different scene for {case.id}")
    stack.enter_context(phase(t, step_us))
    return t


def sense(t, meta):
    return observation(
        t, "servo", meta["prompt"], t.steps, None, True, task=meta["task"], camera_only=True
    )


def swap(meta, pair):
    actor = POLICIES[meta["policy"]]
    actors = [actor(), actor()]
    shadows = [actor(), actor()]
    first_pixels = first_sensor = None
    with ExitStack() as stack:
        twins = [stream(stack, meta, c, r, 1000) for c, r in pair]
        for i in range(min(len(r["actions"]) for _, r in pair)):
            views = [sense(t, meta) for t in twins]
            measurements = [
                {k: v for k, v in obs.items() if k not in ("rgb", "rgb_history")} for obs in views
            ]
            if first_sensor is None and measurements[0] != measurements[1]:
                first_sensor = i
            changed = int(np.any(views[0]["rgb"] != views[1]["rgb"], axis=2).sum())
            if changed and first_pixels is None:
                first_pixels = i
            if i == 0 and (changed or first_sensor is not None):
                raise ValueError("The paired reset leaks the shell placement")
            commands = [actor.act(obs) for actor, obs in zip(actors, views, strict=True)]
            crossed = [
                shadow.act(dict(own, rgb=other["rgb"], rgb_history=other["rgb_history"]))
                for shadow, own, other in zip(shadows, views, reversed(views), strict=True)
            ]
            if commands != [r["actions"][i] for _, r in pair]:
                raise ValueError(f"Nominal policy replay differs at tick {i}")
            if commands[0] != commands[1]:
                return {
                    "seed": pair[0][0].seed,
                    "order": [c.id for c, _ in pair],
                    "first_sensor_tick": first_sensor,
                    "first_pixel_tick": first_pixels,
                    "first_command_tick": i,
                    "different_pixels": changed,
                    "commands": commands,
                    "exchanged": crossed,
                    "swapped_exactly": crossed == commands[::-1],
                }
            for t, action in zip(twins, commands, strict=True):
                t.step(action)
    raise ValueError("No distinct actions within the recorded prefix")


def feedback(meta, case, row):
    actor = POLICIES[meta["policy"]]()
    actions = []
    with ExitStack() as stack:
        t = stream(stack, meta, case, row, 500)
        while not t.done:
            action = actor.act(sense(t, meta))
            if action == "stop":
                break
            t.step(action)
            actions.append(action)
        if t.data.warning.number.any() or t.reason == "invalid_physics":
            raise ValueError(f"Physics warning for {case.id}")
        return {
            "case": case.id,
            "actions_sha256": digest(actions),
            **({"release_pulses": actor.pulses} if hasattr(actor, "pulses") else {}),
            **t.result(),
        }


def audit(folder):
    meta, rows, cases = read_run(folder)
    if (
        meta["protocol"] != FOUR_SERVO
        or meta.get("renderer")
        or meta.get("camera")
        != ("perspective" if meta["policy"] == "four_perspective.py:Policy" else None)
        or meta.get("ball") != "paired"
        or meta["policy"] not in POLICIES
    ):
        raise ValueError(
            "Choose a supported Four Marbles example with --ball paired and its MuJoCo camera"
        )
    pairs = {}
    for c, r in zip(cases, rows, strict=True):
        pairs.setdefault(c.seed, []).append((c, r))
    return {
        "scope": "Nominal RGB exchange from reset to first action difference. Fresh feedback at 500 us. Null sensor tick means equal public readings throughout the compared prefix.",
        "episodes_sha256": hashlib.sha256((folder / "episodes.jsonl").read_bytes()).hexdigest(),
        "exchange": [swap(meta, pair) for pair in pairs.values()],
        "feedback": [feedback(meta, c, r) for c, r in zip(cases, rows, strict=True)],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report = audit(args.folder)
    with args.out.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
