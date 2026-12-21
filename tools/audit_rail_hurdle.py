"""Reproduce the two hurdle profiles from finger impulses and vary the approach."""

import argparse
import hashlib
import json
from pathlib import Path

from lab.cli import _logs, _summary
from lab.experiment import run

from examples.rail_shuttle import Hurdle

TRIALS = Path(__file__).resolve().parents[1] / "docs/research/trials"


def commands(row):
    actor = Hurdle()
    inputs = []
    for i, step in enumerate(row["trajectory"]):
        pads = [
            {"normal_impulse_ns": [round(x, 2) for x in p["normal_impulse_ns"]]}
            for p in row["pad_history"][:i]
        ]
        action = actor.act({"pad_history": pads})
        if action != step["action"] or action != row["calls"][i]["response"]:
            raise ValueError("The live motor trajectory differs from the impulse policy")
        inputs.append(action)
    if actor.act({}) != "stop":
        raise ValueError("Incomplete trajectory")
    return inputs


def replay(seed, actions, dt):
    row = run(
        "reversing-rail",
        seed,
        3,
        interface="servo",
        model="audit",
        rgb=True,
        actions=actions,
        dt=dt,
    )
    if row["physics"]["warnings"] or row["physics"]["external"]:
        raise ValueError("Invalid hurdle physics")
    return {
        "commands_sha256": hashlib.sha256(json.dumps(actions).encode()).hexdigest(),
        "integration_ms": row["integration_ms"],
        "reason": row["reason"],
        "journey": row["journey"],
        "final": row["final"]["measurements"],
    }


def audit(folder):
    rows = {r["seed"]: r for r in _logs(folder).values()}
    if set(rows) != {128, 129} or _summary(list(rows.values())) != json.loads(
        (folder / "summary.json").read_bytes()
    ):
        raise ValueError("Use the first complete level 3 Hurdle pair")
    actions = {s: commands(r) for s, r in rows.items()}
    if actions[128][:6] != actions[129][:6]:
        raise ValueError("Expected matched approaches")
    results = []
    for seed, row in rows.items():
        if (
            row["model"] != "custom/rail_shuttle.py:Hurdle"
            or row["level"] != 3
            or row.get("fitted_pads")
        ):
            raise ValueError("Unexpected policy or fixture")
        # Replay the successful ordinary Shuttle approach with the same
        # drive, load and station, now with the obstacle in its path.
        original = TRIALS / "rail-shuttle-001" / f"reversing-rail-{seed - 64:04}" / "episode.json"
        straight = [t["action"] for t in json.loads(original.read_bytes())["trajectory"]]
        item = {
            "seed": seed,
            "impulse_ns": [round(x, 2) for x in row["pad_history"][5]["normal_impulse_ns"]],
        }
        for key, path in (
            ("matched", actions[seed]),
            ("exchanged", actions[seed ^ 1]),
            ("ordinary", straight),
        ):
            item[key] = [replay(seed, path, dt) for dt in (0.002, 0.001)]
        if (
            item["matched"][0]["journey"] != row["journey"]
            or item["matched"][0]["reason"] != row["reason"]
        ):
            raise ValueError("Recorded outcome changed")
        results.append(item)
    return {
        "scope": "Replays from reset with measured finger impulses. Gap is the vertical distance between the collision rectangle and the hurdle across the width of the obstacle, sampled every integration tick during horizontal overlap.",
        "episodes": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evidence = audit(args.folder)
    with args.out.open("x") as stream:
        print(json.dumps(evidence, indent=2, allow_nan=False), file=stream)
