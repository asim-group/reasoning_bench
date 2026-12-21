"""Replay a fixed sweep with oracle spring and seat across all covered gate settings."""

import argparse
import json
from pathlib import Path

from lab.bayonet_load import fixture, pattern
from lab.experiment import run

from examples.bayonet import move, sequence


def sweep(seed, offset):
    side, shallow, deep, rate = fixture(seed)
    ledge = seed >= 128
    depth = 4.8 if ledge else 6
    path = sequence(0)[:4]
    for start, end in [(0, 27), (27, 54)] if ledge else [(0, 21), (20, 41)]:
        middle = side * (start + offset)
        path.extend(
            [
                move(14, middle, 24, 270),
                move(depth, middle, 24, 280),
                move(depth, side * end, 24, 380),
                move(14, side * end, 24, 280),
            ]
        )
    angle = side * (shallow if rate == 238 else deep)
    z = 5.1 if rate == 238 else 9.6
    return path + [
        move(14, angle, 24, 520),
        move(z, angle, 24, 380),
        move(z, angle, 56, 310),
        move(-50, angle, 56, 460),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for base, offset in ((96, 6), (128, 12), (128, 10), (128, 14)):
        for seed in range(base, base + 8):
            for dt in (0.002, 0.001):
                result = run(
                    "bayonet", seed, 3, interface="servo", actions=sweep(seed, offset), dt=dt
                )
                if result["physics"]["external"] or result["physics"]["warnings"]:
                    raise ValueError(f"Invalid physics for {seed}")
                rows.append(
                    {
                        "seed": seed,
                        "gate_bits": pattern(seed),
                        "offset_deg": offset,
                        "step_ms": result["integration_ms"],
                        "outcome": result["reason"],
                        "peak_n": result["physics"]["peak_hand_force_n"],
                        "angle_deg": result["final"]["measurements"]["yaw_deg"],
                        "hold_ms": result["lock"]["longest_hold_ms"],
                    }
                )
                print(seed, offset, dt, result["reason"], flush=True)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
