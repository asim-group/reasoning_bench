"""Replay a joint sequence on four matched layouts of the covered guides."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from lab.bayonet_load import CARTRIDGE, fixture, pad_friction, pattern
from lab.experiment import run


def matched_seeds(seed):
    if type(seed) is not int or seed < 96:
        raise ValueError("Select a Bayonet recording with covered gates")
    width = 8 if 160 <= seed < CARTRIDGE else 4
    start = seed - seed % width
    matches = [
        other
        for other in range(start, start + width)
        if pad_friction(other) == pad_friction(seed) and fixture(other) == fixture(seed)
    ]
    if {pattern(other) for other in matches} != set(range(4)) or len(matches) != 4:
        raise ValueError("Expected one matched fixture per gate setting")
    return matches


def compare(raw):
    episode = json.loads(raw)
    seed = episode["seed"]
    if (
        episode["task"] != "bayonet"
        or episode["interface"] != "servo"
        or episode["integration_ms"] != 0.25
        or not episode["success"]
    ):
        raise ValueError("Expected a successful 0.25 ms Bayonet servo episode")
    actions = [item["action"] for item in episode["trajectory"]]
    matches = matched_seeds(seed)
    results = []
    for other in [seed] + [n for n in matches if n != seed]:
        for dt in (0.002, 0.001):
            trial = run(
                "bayonet", other, episode["level"], interface="servo", actions=actions, dt=dt
            )
            if trial["physics"]["warnings"] or trial["physics"]["external"]:
                raise ValueError("Invalid physics during gate transfer")
            if other == seed and dt == 0.002:
                for key in ("trajectory", "scene", "reason"):
                    if trial[key] != episode[key]:
                        raise ValueError(f"Original trial failed to reproduce {key}")
            results.append(
                {
                    "seed": other,
                    "gate_bits": pattern(other),
                    "integration_ms": trial["integration_ms"],
                    "outcome": trial["reason"],
                    "executed": len(trial["trajectory"]),
                    "press_and_yaw": trial["final"]["measurements"],
                    "peak_hand_n": trial["physics"]["peak_hand_force_n"],
                }
            )
            print(other, trial["integration_ms"], trial["reason"], flush=True)
    return {
        "scope": (
            "Frozen motor commands across four guide layouts including the keyed seat extension. "
            "Top markings, spring and pad friction are fixed. No further policy queries."
            if seed >= CARTRIDGE
            else "Frozen motor commands across all four gate layouts with fixed seats, spring and pad friction. No further policy queries."
        ),
        "source_seed": seed,
        "episode_sha256": sha256(raw).hexdigest(),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    report = compare(args.episode.read_bytes())
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
