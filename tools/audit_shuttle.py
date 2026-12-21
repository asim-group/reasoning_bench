"""Reconstruct Shuttle decisions from saved RGB and test fixed motor histories."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from lab import rail_hurdle, rail_shuttle
from lab.cli import _logs, _summary
from lab.experiment import run
from PIL import Image

from examples.rail_shuttle import (
    BlindSweep,
    OpenFirst,
    Policy,
    Swing,
    band_offset,
    carriage,
    legend,
)

ACTORS = {f"custom/rail_shuttle.py:{cls.__name__}": cls for cls in (Policy, Swing, OpenFirst)}


def read_case(folder, row):
    """Use only the original prompt and side camera for the decisions."""
    if (
        row["task"] != "reversing-rail"
        or row["level"] != 3
        or row["model"] not in ACTORS
        or row["seed"] not in rail_shuttle.SEEDS
        or row["seed"] in rail_hurdle.SEEDS
        or row["integration_ms"] != (0.125 if row["seed"] in rail_shuttle.BALLAST else 0.25)
    ):
        raise ValueError("Expected a level 3 Shuttle RGB controller")
    inputs = []
    actor = ACTORS[row["model"]]()
    for i, (call, entry) in enumerate(zip(row["calls"], row["trajectory"], strict=True)):
        if len(call["image_sha256"]) != 2:
            raise ValueError("Expected both Shuttle cameras")
        for j, key in enumerate(call["image_sha256"]):
            frame = folder / f"observation-{i}-{j}.png"
            if hashlib.sha256(frame.read_bytes()).hexdigest() != key:
                raise ValueError("Camera file mismatch")
        with Image.open(frame) as im:
            obs = {"prompt": row["prompt"], "rgb_side": np.array(im)}
        action = actor.act(obs)
        if action != call["response"] or action != entry["action"]:
            raise ValueError("Camera decision mismatch")
        inputs.append(obs)
    return inputs


def replay(seed, actions, dt, *, stop_mm=3, fitted_pads=False, joint_profile=None):
    with patch.object(rail_shuttle, "STOP_MM", stop_mm):
        row = run(
            "reversing-rail",
            seed,
            3,
            interface="servo",
            model="audit",
            rgb=True,
            actions=actions,
            fitted_pads=fitted_pads,
            joint_profile=joint_profile,
            dt=dt,
        )
    return {
        "step_ms": row["integration_ms"],
        "reason": row["reason"],
        "output_mm": row["final"]["measurements"]["cart_mm"],
        "index_ms": row["journey"]["index_dwell_ms"],
        "hold_ms": row["journey"]["longest_hold_ms"],
    }


def audit(folder):
    cases = _logs(folder)
    summary = _summary(list(cases.values()))
    if summary != json.loads((folder / "summary.json").read_bytes()):
        raise ValueError("Inconsistent Shuttle summary")
    rows = {r["seed"]: r for r in cases.values()}
    observations = {r["seed"]: read_case(folder / name, r) for name, r in cases.items()}
    result = []
    for seed, row in rows.items():
        obs = observations[seed]
        drive_options = {
            "fitted_pads": row.get("fitted_pads", False),
            "joint_profile": row.get("joint_profile"),
        }
        actions = [t["action"] for t in row["trajectory"]]
        drive, index = legend(obs[0]["rgb_side"])
        spec = rail_shuttle.insert(seed)
        gain = None
        if len(obs) > 5:
            gain = 2 if carriage(obs[5]["rgb_side"]) > index + 5 else 8
        images = [k for c in row["calls"] for k in c["image_sha256"]]
        entry = {
            "seed": seed,
            "direction": [drive, spec.direction],
            "index_mm": [index, spec.station],
            "return_mm": [gain, spec.clearance],
            "reason": row["reason"],
            "journey": row["journey"],
            "final": row["final"]["measurements"],
            "commands_sha256": hashlib.sha256(json.dumps(actions).encode()).hexdigest(),
            "images_sha256": hashlib.sha256("".join(images).encode()).hexdigest(),
            "frozen": replay(seed, actions, 0.001, **drive_options),
        }
        if seed in rail_shuttle.BALLAST:
            entry["depth_mm"] = spec.depth
            if len(obs) > 5:
                offset = band_offset(obs[5]["rgb_side"])
                entry["tip_offset_mm"] = round(float(offset), 5)
                if row["model"] == "custom/rail_shuttle.py:Swing":
                    entry["shallow"] = [bool(offset > (12 if gain == 2 else 6.5)), spec.depth < 40]
            twin = rows.get(seed ^ 1)
            if seed < 104 and twin is not None and len(obs) > 5 and len(observations[seed ^ 1]) > 5:
                if (
                    row["prompt"] != twin["prompt"]
                    or row["calls"][:4] != twin["calls"][:4]
                    or actions[:5] != [t["action"] for t in twin["trajectory"][:5]]
                ):
                    raise ValueError("Expected the same approach and reset images across loads")
                actor = ACTORS[row["model"]]()
                exchanged = [
                    actor.act(observations[seed ^ 1][i] if i == 5 else o) for i, o in enumerate(obs)
                ]
                if exchanged != [t["action"] for t in twin["trajectory"]]:
                    raise ValueError(
                        "Swapping the return view did not reproduce the twin's commands"
                    )
                entry["changed_commands"] = exchanged != actions
                if exchanged != actions:
                    entry["exchanged"] = [replay(seed, exchanged, 0.002, **drive_options)]
        if seed < 68 and (seed ^ 1) in rows:
            # Only the observed return image is exchanged. The incoming
            # motor history, reset RGB and all other images stay intact.
            twin = rows[seed ^ 1]
            if (
                row["prompt"] != twin["prompt"]
                or row["initial"] != twin["initial"]
                or row["trajectory"][:4] != twin["trajectory"][:4]
                or row["pad_history"][:4] != twin["pad_history"][:4]
                or row["calls"][:5] != twin["calls"][:5]
                or row["calls"][5]["image_sha256"][1] == twin["calls"][5]["image_sha256"][1]
            ):
                raise ValueError("Expected matched approaches and divergent return images")
            actor = ACTORS[row["model"]]()
            exchanged = [
                actor.act(observations[seed ^ 1][i] if i == 5 else o) for i, o in enumerate(obs)
            ]
            if exchanged != [t["action"] for t in twin["trajectory"]]:
                raise ValueError("Return photo did not exchange decisions")
            entry["exchanged"] = [
                replay(seed, exchanged, dt, **drive_options) for dt in (0.002, 0.001)
            ]
        if seed in (64, 65):
            blind = BlindSweep()
            sweep = list(blind.commands)
            entry["blind_sweep"] = {
                str(stop): [
                    replay(seed, sweep, dt, stop_mm=stop, **drive_options) for dt in (0.002, 0.001)
                ]
                for stop in (5, 3)
            }
        result.append(entry)
    step = next(iter(rows.values()))["integration_ms"]
    return {
        "scope": f"Each direction, index, return and shallow pair gives the RGB estimate followed by the physical setting. The nominal integration step is {step} ms. Frozen controls use {step / 2} ms. Image digests hash concatenated PNG SHA-256 hex strings in chronological view order. The blind sweep compares prototype and production stops in mm beyond the goal.",
        "summary": summary,
        "episodes": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evidence = audit(args.folder)
    with args.out.open("x") as stream:
        print(json.dumps(evidence, indent=2, allow_nan=False), file=stream)
