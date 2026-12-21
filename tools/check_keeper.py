"""Measure Panda fingertip feedback, then replay each motor trace in a fresh trial.

    python -m tools.check_keeper --out runs/keeper.jsonl

The perturbation is a differential offset in the sum of the two normal loads
after pushes 4 and 7. Half is added to each pad on these samples alone, before
the controller's 0.1 N rounding. The simulator and replay see unmodified loads.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from lab.core import Trial
from lab.experiment import run
from lab.keeper import build
from lab.pads import PadFeedback

from examples.keeper import FixedDeep, FixedMiddle, FixedShallow, Overpress, Policy, Reversed

CONTROLS = (Policy, FixedShallow, FixedMiddle, FixedDeep, Reversed, Overpress)
PROBES = (4, 7)


def pad_input(history, offset_n):
    """Expose only the measured normal pair, with a prescribed post-push offset."""
    readings = []
    for step, sample in enumerate(history, start=1):
        shift = offset_n / 2 if step in PROBES else 0
        readings.append({"normal_n": [force + shift for force in sample["normal_n"]]})
    return {"pad_history": readings}


def measure(case):
    seed, dt, actor_type, offset_n = case
    actor = actor_type()
    commands = []
    with closing(Trial(build(seed, 1), dt=dt)) as t:
        t.pads = PadFeedback(t.model, t.dt)
        while t.used < t.budget and not t.error:
            action = actor.act(pad_input(t.pads.history, offset_n))
            if action == "stop":
                break
            t.act(action)
            commands.append(action)
        measured = t.pads.history

    # Exercise the normal 80 mm withdrawal and 250 ms hold checks. No calls
    # to the actor or access to privileged reference trajectories on replay.
    row = run(
        "spring-latch",
        seed,
        1,
        model="custom",
        interface="servo",
        actions=commands,
        dt=dt,
        rgb=False,
    )
    if row["pad_history"] != measured or row["physics"]["external"] or row["physics"]["warnings"]:
        raise ValueError(f"Unverified replay for {case}")
    return {
        "seed": seed,
        "actor": actor_type.__name__,
        "integration_ms": row["integration_ms"],
        "post_push_offset_n": offset_n,
        "measured_delta_n": [
            round(sum(measured[k - 1]["normal_n"]) - sum(measured[k - 2]["normal_n"]), 4)
            for k in PROBES
            if k < len(commands) and actor_type in (Policy, Reversed)
        ],
        "commands": len(commands),
        "actions_sha256": sha256(json.dumps(commands, allow_nan=False).encode()).hexdigest(),
        "peak_force_n": row["physics"]["peak_hand_force_n"],
        "success": row["success"],
        "outcome": row["reason"],
    }


def check(out):
    variants = [(actor, 0.0) for actor in CONTROLS] + [(Policy, bias) for bias in (0.6, 1.1, -1.5)]
    cases = [
        (seed, dt, actor, offset)
        for dt in (0.002, 0.001)
        for actor, offset in variants
        for seed in range(128, 134)
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with out.open("x") as stream, ProcessPoolExecutor(2) as pool:
        for row in pool.map(measure, cases):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            key = row["integration_ms"], row["actor"], row["post_push_offset_n"]
            counts.setdefault(key, Counter())[row["outcome"]] += 1
    for (ms, name, bias), outcomes in counts.items():
        print(
            f"{ms:g} ms  {name:12}  {bias:+.1f} N  {outcomes['success']}/{sum(outcomes.values())} solved  {outcomes['overload']} overloads"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    check(parser.parse_args().out)
