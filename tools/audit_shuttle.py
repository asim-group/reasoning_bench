"""Reconstruct Shuttle decisions from saved RGB and test fixed motor histories."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from lab import rail_shuttle
from lab.cli import _logs, _summary
from lab.experiment import run
from PIL import Image

from examples.rail_shuttle import BlindSweep, Policy, carriage, legend


def read_case(folder, row):
    """Use only the original prompt and side camera for the decisions."""
    if (row["task"], row["level"], row["model"], row["integration_ms"]) != (
        "reversing-rail",
        3,
        "custom/rail_shuttle.py:Policy",
        0.25,
    ) or row["seed"] not in rail_shuttle.SEEDS:
        raise ValueError("Expected a level 3 Shuttle RGB controller")
    inputs = []
    actor = Policy()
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


def replay(seed, actions, dt, *, stop_mm=3, fitted_pads=False):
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
        fitted = row.get("fitted_pads", False)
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
            "frozen": replay(seed, actions, 0.001, fitted_pads=fitted),
        }
        if seed < 68:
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
            actor = Policy()
            exchanged = [
                actor.act(observations[seed ^ 1][i] if i == 5 else o) for i, o in enumerate(obs)
            ]
            if exchanged != [t["action"] for t in twin["trajectory"]]:
                raise ValueError("Return photo did not exchange decisions")
            entry["exchanged"] = [
                replay(seed, exchanged, dt, fitted_pads=fitted) for dt in (0.002, 0.001)
            ]
        if seed in (64, 65):
            blind = BlindSweep()
            sweep = list(blind.commands)
            entry["blind_sweep"] = {
                str(stop): [
                    replay(seed, sweep, dt, stop_mm=stop, fitted_pads=fitted)
                    for dt in (0.002, 0.001)
                ]
                for stop in (5, 3)
            }
        result.append(entry)
    return {
        "scope": "Each direction, index and return pair gives the RGB estimate followed by the physical setting. The nominal integration step is 0.25 ms. Frozen controls use 0.125 ms. Image digests hash concatenated PNG SHA-256 hex strings in chronological view order. The blind sweep compares prototype and production stops in mm beyond the goal.",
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
