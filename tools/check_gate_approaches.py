"""Measure paired Escapement handoffs without rendering, scoring or changing replay.

    python -m tools.check_gate_approaches --workers 2 --out runs/approaches.json

Run both stop directions from home using the pinned commands for each deck
at 1 and 0.5 ms. On the shared seeds also deliberately drive the other deck
at 1 ms. These crossed histories are offline counterexamples, never replays.
Measurements retained on the final three 50 ms camera clocks include exact
paired state, render transforms and quantized robot feedback comparisons.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze import gate_start
from marble_maze.layout import PITCH, cases
from marble_maze.servo import ServoTrial

from reasoning_bench.protocol import MARBLE
from reasoning_bench.robots import select_robot
from tools.check_gate_phases import phase
from tools.check_turnstile import packet


def snapshot(t, center):
    """Keep local SI state private. Publish only distance and speed diagnostics."""
    d = t.data
    state = (d.qpos, d.qvel, d.ctrl, d.qacc_warmstart)
    poses = (d.geom_xpos, d.geom_xmat, d.cam_xpos, d.cam_xmat)
    readings = {
        "tick": t.steps,
        "xyz_mm": (1000 * t.local).round(6).tolist(),
        "velocity_mm_s": (1000 * t.velocity).round(6).tolist(),
        "speed_mm_s": round(float(1000 * np.linalg.norm(t.velocity)), 6),
        "cell_error_mm": round(float(1000 * np.linalg.norm(t.local[:2] - center)), 6),
        "raised": bool(t.grasped and t.lifted and d.qpos[2] >= 0.04),
    }
    # Compare before rounding. Pose equality excludes lighting and rasterization.
    signature = tuple(b"".join(v.tobytes() for v in group) for group in (state, poses))
    return readings, (*signature, packet(t))


def measure(case, arm, source, target, step_us):
    """All control increments start at home, including deliberately mismatched runs."""
    with closing(
        ServoTrial(
            case.layout, arm=arm, camera="perspective", union_deck=target, wrist_sensors=True
        )
    ) as t:
        # Validate the target even when explicitly testing the other command source.
        local = gate_start.commands(case, t.scene_hash, union_deck=target)
        commands = local if source == target else gate_start.commands(case, union_deck=source)
        m = t.model
        center = m.body("turnstile").pos[:2].copy()
        center[np.argmin(center)] -= PITCH / 2
        blade = m.geom("vane").id
        angle = m.joint("check").qposadr[0]
        integrate = t._integrate
        peak = 0.0
        first = None
        frames, signatures = [], []

        def monitor():
            nonlocal peak, first
            integrate()
            peak = max(peak, abs(float(t.data.qpos[angle])))
            if first is None and blade in t.data.contact.geom:
                first = round(1000 * (t.data.time - m.opt.timestep), 4)

        # Monitor both vetoes at the native substep cadence. Keep the physics
        # running to diagnose failures, without enabling a policy or a score.
        with patch.object(t, "_integrate", monitor), phase(t, step_us):
            for command in commands:
                t.step(command)
                if t.done:
                    break
                if t.steps > len(commands) - 3:
                    frame, signature = snapshot(t, center)
                    frames.append(frame)
                    signatures.append(signature)

        result = {
            "executed": t.steps,
            "termination": t.reason or None,
            "first_vane_contact_ms": first,
            "max_abs_vane_rad": round(peak, 9),
            "frames": frames,
        }
        if t.done:
            result["terminal_xyz_mm"] = (1000 * t.local).round(6).tolist()
        return commands, result, signatures


def compare(job):
    seed, source, target, step_us = job
    _, arm = select_robot("so101", task=MARBLE)
    a, b = sorted(cases(seeds=(seed,), maze="escapement"), key=lambda c: c.variant)
    if a.variant != "A" or b.variant != "B" or a.layout.gate != -b.layout.gate:
        raise ValueError(f"Expected ordered stop twins for seed {seed}")
    commands, ra, sa = measure(a, arm, source, target, step_us)
    other, rb, sb = measure(b, arm, source, target, step_us)
    if commands != other:
        raise ValueError(f"Different command histories for seed {seed}")

    result = {
        "seed": seed,
        "commands": "union" if source else "original",
        "deck": "union" if target else "original",
        "step_us": step_us,
        "ticks": len(commands),
        "three_frame_match": len(sa) == len(sb) == 3 and sa == sb,
    }
    if ra == rb:
        result["both"] = ra
    else:
        result.update(A=ra, B=rb)
    return result


def jobs():
    shared = gate_start.counts().keys() & gate_start.counts(union_deck=True).keys()
    for union in (True, False):
        group = gate_start.counts(union_deck=union)
        for step_us in (1000, 500):
            for seed in sorted(group, key=lambda x: (x in shared, x)):
                yield seed, union, union, step_us
    for union in (True, False):
        for seed in sorted(shared):
            yield seed, union, not union, 1000


def audit(workers=1):
    """Keep early terminations and unequal twins as observations in the output."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = []
        for record in pool.map(compare, jobs()):
            results.append(record)
            frames = record.get("both", {}).get("frames")
            print(
                record["seed"],
                record["commands"],
                record["deck"],
                record["step_us"],
                record["three_frame_match"],
                max((f["cell_error_mm"] for f in frames or ()), default=None),
                max((f["speed_mm_s"] for f in frames or ()), default=None),
                flush=True,
            )
    return {
        "scope": "Offline pre-contact diagnostics. No policy, images, action after handoff or score. Crossed decks are deliberate counterexamples.",
        "three_frame_match": "Exact equality of qpos, qvel, ctrl, warmstart, geometry and camera transforms, and binned robot measurements including wrist loads, on the last three camera clocks. False also covers truncated histories.",
        "mujoco": mj.__version__,
        "approach_sha256": {"original": gate_start.DIGEST, "union": gate_start.UNION_DIGEST},
        "pairs": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists() or args.workers < 1:
        cli.error("Use a new report path and positive worker count")
    result = audit(args.workers)
    with args.out.open("x") as stream:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=stream)
