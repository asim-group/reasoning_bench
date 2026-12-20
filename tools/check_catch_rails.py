"""Verify the passive spring force and compare identical no-drop controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from lab.experiment import run
from lab.moving_catch import CABLE, HISTORY


def inspect_case(args):
    seed, dt = args
    states = {}
    errors = np.zeros(3)
    suspended = []

    def watch(t):
        m, d = t.model, t.data
        x = d.body("carriage").xpos[0]
        index = m.joint("travel").dofadr[0]
        springs = d.qfrc_spring[index]
        tension = (d.ten_length - m.tendon_lengthspring[:, 0]) * m.tendon_stiffness
        errors[:] = np.maximum(
            errors,
            [
                abs(springs - 0.85 * (0.366 - x)),
                abs(springs - tension.sum()),
                abs(d.qfrc_actuator[index]),
            ],
        )
        if t.used in (5, 6):
            states[t.used] = (float(x * 1000), float(d.qvel[index] * 1000))

    row = run("moving-catch", seed, 3, interface="joints", dt=dt, on_step=watch, rgb=False)
    # Keep the gripper at the same raised pose through the whole legal window.
    commands = [s["action"] for s in row["trajectory"][:6]]
    if len(commands) != 6:
        raise ValueError(f"Unable to reach the comparison pose at seed {seed}")
    wait = [*commands[-1][:-1], 4200]

    def measure(t):
        if t.used >= 6:
            suspended.append(float(t.data.body("carriage").xpos[0] * 1000))

    empty = run(
        "moving-catch",
        seed,
        3,
        interface="joints",
        dt=dt,
        actions=commands + [wait, wait],
        on_step=measure,
        rgb=False,
    )
    if any(t["physics"]["warnings"] or t["physics"]["external"] for t in (row, empty)):
        raise ValueError("Unexpected simulator intervention")
    if empty["reason"] != "late_catch" or empty["ride"]["entry"] is not None:
        raise ValueError("Suspended control did not reach the deadline cleanly")

    def reading(i):
        return dict(
            zip(("position_mm", "speed_mm_s"), (round(v, 5) for v in states[i]), strict=True)
        )

    result = {
        "seed": seed,
        "integration_ms": row["integration_ms"],
        "scene": row["scene"],
        "outcome": row["reason"],
        "lift": reading(5),
        "hold": reading(6),
        "max_spring_error_n": float(errors[0]),
        "max_tension_error_n": float(errors[1]),
        "max_drive_n": float(errors[2]),
        "penetration_mm": row["physics"]["penetration_mm"],
        "entry": row["ride"]["entry"],
        "landing": row["ride"]["landing"],
        "suspended_outcome": empty["reason"],
    }
    return result, commands, np.asarray(suspended)


def compare(trials):
    """Measure gaps only during simultaneous eligibility on the same clock."""
    data = {
        (row["seed"], row["integration_ms"]): (commands, trace) for row, commands, trace in trials
    }
    pairs = [
        *combinations(range(CABLE, CABLE + 4), 2),
        *((i, i + 1) for i in range(CABLE + 4, CABLE + len(HISTORY), 2)),
    ]
    for a, b in pairs:
        start = 40 if a < CABLE + 4 else 58
        for ms in (0.5, 0.25):
            ca, x = data[a, ms]
            cb, y = data[b, ms]
            if ca != cb:
                raise ValueError("The actions leading to the hold differ")
            n = min(len(x), len(y))
            u, v = x[:n], y[:n]
            legal = (u >= start) & (u <= 114) & (v >= start) & (v <= 114)
            if not legal.any():
                raise ValueError("No common entry window")
            yield {
                "seeds": [a, b],
                "integration_ms": ms,
                "window_start_mm": start,
                "samples": int(legal.sum()),
                "min_gap_mm": round(float(abs(u - v)[legal].min()), 5),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    work = [(i, dt) for i in range(CABLE, CABLE + len(HISTORY)) for dt in (0.002, 0.001)]
    with ProcessPoolExecutor(2) as pool:
        trials = list(pool.map(inspect_case, work))
    info = {
        "scope": "Level 3 at fixed observation times. Gaps assume unloaded motion until entry.",
        "cases": [r for r, _, _ in trials],
        "separations": list(compare(trials)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        print(json.dumps(info, indent=2, allow_nan=False), file=stream)
