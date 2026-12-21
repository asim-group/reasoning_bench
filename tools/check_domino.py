"""Check executed Domino Fork servo commands at progressively finer physics steps."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from lab import experiment
from lab.catalog import build
from lab.cli import _logs
from lab.core import Trial
from lab.experiment import dump, run


def measure(record, commands, refinement):
    """Track physical contact at every integration step, including within a command."""
    peak = 0.0
    contacts = {}
    excess = 0.0
    first_touch = {}
    peak_command = None
    elapsed_ms = None
    longest = 0.0
    wrench = np.empty(6)

    def observe(trial):
        nonlocal peak, contacts, excess, peak_command, elapsed_ms, longest
        data, model = trial.data, trial.model
        longest = max(longest, trial.stall * trial.dt)
        # The last two coordinates are the Panda's finger slides.
        for value, (lower, upper) in zip(data.qpos[-2:], model.jnt_range[-2:], strict=True):
            excess = max(excess, lower - value, value - upper)
        if trial.force > 0.1:
            first_touch.setdefault(trial.used, trial.ticks)
        if trial.force <= peak:
            return
        peak = trial.force
        peak_command = trial.used
        if peak_command in first_touch:
            elapsed_ms = round((trial.ticks - first_touch[peak_command]) * trial.dt * 1000, 3)
        contacts = {}
        for i, (a, b) in enumerate(data.contact.geom):
            if model.geom_contype[b] == 16:
                a, b = b, a
            if model.geom_contype[a] != 16:
                continue
            mj.mj_contactForce(model, data, i, wrench)
            if wrench[0] > 0:
                target = model.body(model.geom_bodyid[b]).name
                contacts[target] = contacts.get(target, 0.0) + wrench[0]

    def refined_trial(design, *, dt):
        # Keep the outer interval fixed. Only this offline diagnostic can
        # request additional substeps beyond those in the scored profile.
        design.substeps *= refinement
        return Trial(design, dt=dt)

    with patch.object(experiment, "Trial", refined_trial):
        result = run(
            "domino-fork",
            record["seed"],
            record["level"],
            interface="servo",
            actions=commands,
            dt=record["step_ms"] / 1000,
            palm_profile=record.get("palm_profile"),
            joint_profile=record.get("joint_profile"),
            domino_profile=record.get("domino_profile"),
            on_step=observe,
        )
    if refinement == 1:
        for key in ("physics", "final", "integration_ms", "success", "trajectory"):
            if result[key] != record[key]:
                raise ValueError(f"Nominal replay differs in {key}, seed {record['seed']}")
    if not np.isclose(sum(contacts.values()), peak):
        raise ValueError("Missing hand contact at peak load")
    return {
        "integration_ms": result["integration_ms"],
        "commands": len(result["trajectory"]),
        "result": result["reason"],
        "peak_command": peak_command,
        "ms_from_first_touch_in_command": elapsed_ms,
        "longest_above_75n_ms": round(longest * 1000, 4),
        "normal_impulse_ns": result["normal_impulse_ns"],
        "peak_contact_n": {k: round(v, 3) for k, v in contacts.items()},
        "jaw_overtravel_mm": round(float(excess) * 1000, 5),
        "fallen": result["final"]["measurements"]["fallen_counts"],
        **result["physics"],
    }


def replay(source, record, refinements):
    if record["task"] != "domino-fork" or record["interface"] != "servo":
        raise ValueError("Expected Domino Fork servo trajectories")
    commands = [s["action"] for s in record["trajectory"]]
    return {
        "source": source,
        "seed": record["seed"],
        "level": record["level"],
        "outcome": record["reason"],
        "commands_sha256": sha256(json.dumps(commands, allow_nan=False).encode()).hexdigest(),
        "steps": [measure(record, commands, factor) for factor in refinements],
        "requested": build(record["task"], record["seed"], record["level"]).reference,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=range(1, 6), default=2)
    args = parser.parse_args()
    rows = []
    for folder in args.folders:
        for case, record in _logs(folder).items():
            row = replay(folder.name, record, [2**i for i in range(args.steps)])
            print(folder.name, case, [s["result"] for s in row["steps"]], flush=True)
            rows.append(row)
    dump(
        args.out,
        {
            "mujoco": mj.__version__,
            "scope": (
                "Only executed motor commands are replayed. A model stop becomes plan_ended. "
                "Each refinement halves the physics step at fixed outer interval. "
                "Requested branches are looked up after simulation. No rescoring."
            ),
            "replays": rows,
        },
    )


if __name__ == "__main__":
    main()
