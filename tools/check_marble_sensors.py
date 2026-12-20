"""Audit SO-101 precision Marble Maze sensors and low-angle rolling.

Run python tools/check_marble_sensors.py --out runs/marble-sensors.json.
No model requests or rendering. The camera callback uses an empty image so
only telemetry is compared. The ball-location control is an offline initial
condition sweep. Neither the physical parameters nor the scored tasks change.
"""

import argparse
import json
from collections import Counter
from contextlib import closing
from math import radians, sin
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.bimanual import scene
from marble_maze.control import LIFT, MarbleTrial, handles, sensor_readings
from marble_maze.layout import GOAL, START, N, pair, xy
from marble_maze.precision import PRECISION_SUITES
from marble_maze.scene import HALF_SPAN, RADIUS, SLOT_WIDTH

from reasoning_bench.physics_check import _sample
from reasoning_bench.protocol import MARBLE, observation
from reasoning_bench.robot_tools import commands
from reasoning_bench.robots import select_robot


def pickup():
    obs = {"task": MARBLE, "track": "continuous", "remaining": 600, "grasped": False}
    normal = commands(dict(obs, marble=[*xy(START), 0, 0]), "pick_up", {})
    camera = commands(obs, "pick_up", {})
    if len(normal) != 26 or len(camera) != 36 or normal != camera[:26]:
        raise ValueError("Expected the same 26 pickup strokes followed by ten settling strokes")
    return camera


def numeric(obs):
    return [*obs["wrist_load_n"], *obs["proprio"], *obs["robot"]["qpos"], *obs["robot"]["qvel"]]


def sample(t):
    raw = {
        "proprio": t.proprio(),
        "wrist_load_n": t.wrist_loads(),
        "robot": {"name": "so101", **t.drive.joint_state(t.data)},
    }
    public = observation(t, "continuous", "", t.steps, None, True, task=MARBLE, camera_only=True)
    expected = sensor_readings(t, raw)
    if (
        "marble" in public
        or any(public[k] != v for k, v in expected.items())
        or public["time_ms"] != 50 * t.steps
    ):
        raise ValueError("Unexpected camera-only callback")
    # Include any future non-image telemetry. JSON distinguishes +0.0 from -0.0.
    state = {k: v for k, v in public.items() if k not in ("rgb", "rgb_history")}
    return numeric(raw), json.dumps(state, sort_keys=True, allow_nan=False), t.marble()


def check(t):
    if (
        t.done
        or not t.lifted
        or not t.grasped
        or t.contact_steps
        or t.data.warning.number.any()
        or t.data.qfrc_applied.any()
        or t.data.xfrc_applied.any()
    ):
        raise ValueError(f"Unexpected motion or collision: {t.result()}")


def trace(layout, arm, actions, cell=None):
    with closing(MarbleTrial(layout, arm=arm, occlusion="hard", camera_only=True)) as t:
        t.robot = "so101"
        if cell is not None:
            # One initialization before any simulation step. All states then
            # evolve freely through the same two arm commands and contacts.
            t.data.joint("marble").qpos[:2] = xy(cell)
            mj.mj_forward(t.model, t.data)
            t.local = t._local()
        with patch.object(t, "image", return_value=np.zeros((1, 1, 3), dtype=np.uint8)):
            rows = [sample(t)]
            for a in actions:
                t.step(a)
                rows.append(sample(t))
        check(t)
        raw, public, marbles = zip(*rows, strict=True)
        return np.array(raw), public, np.array(marbles)


def paired(arm, actions):
    delta = np.zeros(3)
    mismatches = []
    counts = {}
    for split in ("dev", "test"):
        counts[split] = len(PRECISION_SUITES[split])
        for seed in PRECISION_SUITES[split]:
            a, b = pair(seed, maze="precision")
            u, left, x = trace(a, arm, actions)
            v, right, y = trace(b, arm, actions)
            d = np.abs(u - v)
            delta = np.maximum(delta, [d[:, :2].max(), d[:, 2:9].max(), d[:, 9:].max()])
            if left != right or np.any(d) or not np.array_equal(x, y):
                mismatches.append(seed)
    return {
        "pairs": counts,
        "samples_per_episode": len(actions) + 1,
        "max_raw_difference": {"wrist_n": delta[0], "proprio": delta[1], "joints": delta[2]},
        "mismatched_seeds": mismatches,
    }


def fit_error_mm(readings, y_mm):
    # Leave out the measured location when fitting each linear calibration.
    errors = []
    for i in range(len(readings)):
        mask = np.arange(len(readings)) != i
        slope, intercept = np.polyfit(readings[mask], y_mm[mask], 1)
        errors.append(abs(slope * readings[i] + intercept - y_mm[i]))
    return round(float(max(errors)), 6)


def placement(layout, arm, actions):
    cells = [(i, j) for i in range(N) for j in range(N) if (i, j) not in (layout.pit, GOAL)]
    rows = [trace(layout, arm, actions, cell=c) for c in cells]
    raw = np.array([r[0] for r in rows])
    public = [r[1] for r in rows]
    pos = np.array([r[2] for r in rows])[:, :, :2] * 1000
    snapshots = {}
    for i in (0, 26, 36):
        sensor = raw[:, i]
        classes = Counter(s[i] for s in public)
        stats = {
            "six_decimal_states": len(np.unique(np.round(sensor, 6), axis=0)),
            "public_states": len(classes),
            "public_group_sizes": sorted(classes.values(), reverse=True),
        }
        if i:
            # A static load balance is deliberately also tested while the
            # tray is moving. Compare to the actual position at that instant.
            load_x = 1000 * HALF_SPAN * (sensor[:, 0] - sensor[:, 1]) / (0.003 * 9.81)
            stats.update(
                max_static_wrist_x_error_mm=round(float(abs(load_x - pos[:, i, 0]).max()), 6),
                max_fit_height_y_error_mm=fit_error_mm(sensor[:, 4], pos[:, i, 1]),
                max_fit_joint3_y_error_mm=fit_error_mm(sensor[:, 11], pos[:, i, 1]),
            )
        snapshots[i] = stats
    return {
        "scope": "Counterfactual initial cells on precision 0A, excluding the pit and goal. Raw Y estimates use a leave-one-cell-out linear fit. Counts describe distinguishable telemetry, independent of RGB.",
        "cells": len(cells),
        "max_motion_mm": round(float(np.linalg.norm(pos - pos[:, 0:1], axis=2).max()), 5),
        "snapshots_by_tick": snapshots,
        "public_histories_at_20hz": len(set(public)),
        "public_states_by_tick": [len(set(states)) for states in zip(*public, strict=True)],
    }


def rolling(layout, arm, actions):
    _, m = scene(layout, None, occlusion="hard")
    gravity = float(-m.opt.gravity[2])
    angles = [0.02, 0.10, 0.15, 0.50]
    stand = []
    for dt in (0.001, 0.0005):
        # Only the separate stand calibration changes integration step.
        m.opt.timestep = dt
        slopes = []
        for a in angles:
            fit = _sample(m, 0.75, angle=radians(a))
            ideal = 5 / 7 * gravity * sin(radians(a))
            slopes.append([a, round(fit["travel_mm"], 6), round(fit["measured_m_s2"] / ideal, 6)])
        stand.append(
            {
                "integration_ms": dt * 1000,
                "fall_m_s2": round(_sample(m, 0.1, drop=True)["measured_m_s2"], 7),
                "level_drift_mm": round(_sample(m, 0.75)["max_drift_mm"], 7),
                "slopes": slopes,
            }
        )
    loaded = []
    for a in [0, *angles]:
        with closing(MarbleTrial(layout, arm=arm, occlusion="hard", camera_only=True)) as t:
            for command in actions:
                t.step(command)
            start = t.local[0]
            displacement = []
            for _ in range(15):
                t.step(handles(LIFT, pitch=radians(a)))
                displacement.append(round(float((t.local[0] - start) * 1000), 6))
            check(t)
            loaded.append(
                [
                    a,
                    round(float(np.degrees(t.proprio()[4])), 6),
                    displacement[0],
                    displacement[4],
                    displacement[-1],
                ]
            )
    return {
        "gravity_m_s2": gravity,
        "ball_mass_g": float(m.body("ball").mass[0] * 1000),
        "max_contact_margin_mm": float(m.geom_margin.max() * 1000),
        "max_contact_gap_mm": float(m.geom_gap.max() * 1000),
        "slot_clearance_per_side_mm": round((SLOT_WIDTH / 2 - RADIUS) * 1000, 5),
        "stand_columns": ["pitch_deg", "travel_750ms_mm", "acceleration_ratio_to_ideal_rolling"],
        "stand": stand,
        "so101_columns": [
            "pitch_command_deg",
            "final_pitch_deg",
            "x_50ms_mm",
            "x_250ms_mm",
            "x_750ms_mm",
        ],
        "so101": loaded,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    _, arm = select_robot("so101", task=MARBLE)
    actions = pickup()
    layout = pair(0, maze="precision")[0]
    report = {
        "scope": "Precision Marble Maze, paired SO-101 arms and hard cover. Sensor audit only. An empty image replaces rendering for 20 Hz callbacks. Tick 26 is the regular pickup endpoint, tick 36 includes a 500 ms level hold.",
        "mujoco": mj.__version__,
        "rolling": rolling(layout, arm, actions),
        "placement": placement(layout, arm, actions),
        "paired": paired(arm, actions),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
    snapshots = report["placement"]["snapshots_by_tick"]
    print("Public sensor states by tick", {i: r["public_states"] for i, r in snapshots.items()})
    print("Mismatched A/B seeds", report["paired"]["mismatched_seeds"])
    if report["paired"]["mismatched_seeds"] or snapshots[36]["public_states"] != 1:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
