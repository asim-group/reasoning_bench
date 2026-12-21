"""Measure support and grip forces on the direct SO-101 fixture without a renderer.

    python -m tools.check_marble_support --out runs/support/summary.json --raw runs/support/trace.npz

These are mechanical probes of Runoff 0A, separate from policy scores. A
'stopped' outcome means the fixed command script ended. The welded control
replays the same one-sided latch with its original failure threshold.
The optional raw file stores the 20 Hz commands and every integration step.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.bimanual import SIDES
from marble_maze.layout import pair
from marble_maze.servo import ServoTrial
from marble_maze.support import ContactStandTrial

from examples.servo_marble import CARRY, HOME, PITCH, ROLL, pickup
from reasoning_bench.robots import select_robot

COLUMNS = [
    "time_s",
    "height_mm",
    "left_support_z_n",
    "right_support_z_n",
    "support_contacts",
    "penetration_mm",
    "grip_sum_z_n",
]


def scripts():
    """Freeze each joint command before simulation. Targets advance every millisecond."""
    wait = [0.0] * 12
    pickup_targets = [pickup(k) for k in range(29)]
    tilt_targets = [CARRY + 0.021 * np.sin(k * np.pi / 8) * (PITCH - ROLL) for k in range(1, 17)]
    moves = [[1.0, 1.0, *dq] for dq in np.diff([HOME, *pickup_targets, *tilt_targets], axis=0)]
    lift = moves[: len(pickup_targets)]
    return {
        "rest": [wait] * 40,
        "pickup": lift,
        "pickup_tilt": moves,
        "delayed_pair": [wait] * 6 + lift,
        "delayed_left": [wait] * 6 + [[1.0, 0.0] + [0.0] * 10] + lift,
        "delayed_right": [wait] * 6 + [[0.0, 1.0] + [0.0] * 10] + lift,
    }


def support_reactions(t, rails):
    """Measure the world's force on the tray, including tangential components."""
    m, d = t.model, t.data
    load = np.zeros(2)
    depth, count = 0.0, 0
    local = np.empty(6)
    for k, contact in enumerate(d.contact):
        first, second = contact.geom
        if first in rails:
            side, sign = rails[first], 1
        elif second in rails:
            side, sign = rails[second], -1
        else:
            continue
        mj.mj_contactForce(m, d, k, local)
        # Contact frame rows are basis vectors. Positive force acts on geom 2.
        load[side] += sign * (contact.frame.reshape(3, 3)[:, 2] @ local[:3])
        depth = max(depth, -contact.dist * 1000)
        count += 1
    return *load, count, depth


def measure(t, commands, parts):
    """Hold each controller output for one or two steps, always totalling 1 ms."""
    m, d = t.model, t.data
    physical = isinstance(t, ContactStandTrial)
    rails = {}
    if physical:
        rails = {m.geom("support_" + side).id: i for i, side in enumerate(SIDES)}
    samples = []
    advance = t._integrate
    start = t.local[:2].copy()
    original_dt = m.opt.timestep

    def integrate():
        for _ in range(parts):
            advance()
            # The next mj_forward replaces the forces from the actual integration.
            if physical and d.eq_active[t.stand]:
                raise RuntimeError("Stand equality activated")
            samples.append(
                [d.time, 1000 * d.qpos[2], *support_reactions(t, rails), sum(t.wrist_loads())]
            )

    with patch.object(t, "_integrate", integrate):
        m.opt.timestep = original_dt / parts
        try:
            for command in commands:
                t.step(command)
                if t.done:
                    break
        finally:
            m.opt.timestep = original_dt
    trace = np.asarray(samples)
    if (
        t.reason == "invalid_physics"
        or d.warning.number.any()
        or d.qfrc_applied.any()
        or d.xfrc_applied.any()
        or not np.isfinite(trace).all()
    ):
        raise RuntimeError("Invalid trial dynamics")
    supported = trace[:, 4] > 0
    raised = trace[:, 1] >= 40
    support = trace[:, 2] + trace[:, 3]
    last = trace[supported, 0]
    return {
        "outcome": t.result()["reason"],
        "elapsed_ms": round(float(d.time) * 1000, 2),
        "end_height_mm": round(float(trace[-1, 1]), 6),
        "end_support_n": trace[-1, 2:4].round(6).tolist(),
        "end_grip_sum_n": round(float(trace[-1, 6]), 6),
        "end_contacts": int(trace[-1, 4]),
        "last_contact_ms": round(float(last[-1]) * 1000, 2) if last.size else None,
        "contacts_while_raised": int(np.count_nonzero(supported & raised)),
        "peak_support_n": round(float(support.max()), 6),
        "peak_penetration_mm": round(float(trace[:, 5].max()), 6),
        "peak_grip_n": round(t.max_load, 6),
        "peak_grip_nm": round(t.max_moment, 6),
        "peak_motor_nm": round(t.max_effort, 6),
        "peak_ball_n": round(t.peak, 6),
        "ball_displacement_mm": (1000 * (t.local[:2] - start)).round(6).tolist(),
    }, trace


def audit():
    _, arm = select_robot("so101", task="marble-maze")
    layout = pair(0, maze="runoff")[0]
    summary = {"case": "mr-0000-A", "ball": "solid", "columns": COLUMNS, "runs": {}}
    raw = {}
    programs = scripts()
    for name in [*programs, "welded_right"]:
        baseline = name == "welded_right"
        factory = ServoTrial if baseline else ContactStandTrial
        commands = programs["delayed_right" if baseline else name]
        raw[name + "_commands"] = np.asarray(commands)
        for parts in (1, 2):
            key = f"{name}_{1000 // parts}us"
            with closing(factory(layout, arm=arm)) as trial:
                m = trial.model
                mass = m.body_mass[trial.board] + m.body("ball").mass[0]
                summary["weight_n"] = round(float(-m.opt.gravity[2] * mass), 6)
                summary["runs"][key], raw[key] = measure(trial, commands, parts)
    return summary, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="Optional .npz of commands and substep traces")
    args = parser.parse_args()
    summary, raw = audit()
    if args.raw:
        args.raw.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.raw, **raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
