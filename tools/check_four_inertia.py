"""Measure four-ball hidden inertia with fixed ramps and equal SO-101 inputs.

    python -m tools.check_four_inertia --render --out runs/four-inertia.json

--render requires OpenGL. Without it this tool checks public robot readings
and physical responses, leaving pixel parity unverified. No controller sees
the hidden patterns or receives any simulator state.
"""

import argparse
import hashlib
import json
from contextlib import closing
from math import cos, sin
from pathlib import Path

import mujoco as mj
import numpy as np
from four_marbles.inertia import INNER_RATIO, SHELLS, set_inertias
from four_marbles.layout import pair
from four_marbles.servo import FourServoTrial
from marble_maze.scene import RADIUS

from examples.servo_marble import CARRY, HOME, PITCH, pickup
from reasoning_bench.robots import select_robot
from tools.check_four_rolling import STEPS, fixture
from tools.check_turnstile import packet

ANGLE = 0.04
DURATION_MS = 300


def ramp(pattern, treatment, dt_ms):
    """Four independent parallel lanes straddling a seam at x = 75 mm."""
    m, d, surface = fixture(pair(0)[0], treatment, dt_ms, ANGLE)
    set_inertias(m, pattern)
    tangent = np.array([cos(ANGLE), 0, -sin(ANGLE)])
    normal = np.array([sin(ANGLE), 0, cos(ANGLE)])
    pos = d.qpos.reshape(4, 7)[:, :3]
    pos[:] = 0.0735 * tangent + RADIUS * normal
    pos[:, 1] = [-0.06, -0.02, 0.02, 0.06]
    local = pos.copy()
    extra = 0
    for _ in range(round(DURATION_MS / dt_ms)):
        if surface is not None:
            local[:, 0] = pos @ tangent
            local[:, 2] = pos @ normal
            surface.select(local)
        mj.mj_step(m, d)
        extra += d.ncon > 4
    if d.warning.number.any() or d.xfrc_applied.any() or d.qfrc_applied.any():
        raise ValueError("Invalid ramp dynamics")
    speed = 1000 * (d.qvel.reshape(4, 6)[:, :3] @ tangent)
    types = np.isin(np.arange(4), SHELLS[pattern])
    return {
        "elapsed_ms": round(float(d.time * 1000), 5),
        "speed_mm_s": speed.round(5).tolist(),
        "shell_solid_ratio": round(float(speed[types].mean() / speed[~types].mean()), 6),
        "extra_contact_ms": extra * dt_ms,
    }


def commands():
    """One precomputed 20 Hz motor stream for every pattern."""
    targets = [pickup(i) for i in range(29)] + [
        CARRY + PITCH * min(0.02, 0.005 * i) for i in range(1, 13)
    ]
    return [[1, 1, *delta.tolist()] for delta in np.diff([HOME, *targets], axis=0)]


def servo(render):
    """Hold geometry, initial coordinates, arm commands and cameras fixed."""
    _, arm = select_robot("so101", task="four-marbles")
    controls = commands()
    scenes = {}
    sensors = {}
    motion = {}
    pixels = {}
    after = []
    for camera in [None, "skylight"] if render else [None]:
        frames = []
        for pattern in (None, *SHELLS):
            with closing(
                FourServoTrial(
                    pair(0)[0],
                    arm=arm,
                    camera=camera,
                    wrist_sensors=True,
                    union_deck=True,
                    pattern=pattern,
                )
            ) as t:
                if render:
                    frames.append(t.image().copy())
                if camera is not None:
                    continue
                name = pattern or "all_solid"
                scenes[name] = t.scene_hash
                sensors[name] = [packet(t)]
                for step, action in enumerate(controls):
                    if step == 29:
                        start = t.local.copy()
                    t.step(action)
                    if t.done:
                        raise ValueError(f"{name} stopped on tick {t.steps}: {t.reason}")
                    sensors[name].append(packet(t))
                if render and pattern:
                    after.append(t.image().copy())
                motion[name] = {
                    "seconds": round(t.data.time, 6),
                    "pitch_rad": round(t.proprio()[4], 6),
                    "pitch_displacement_mm": (1000 * (t.local[:, 0] - start[:, 0]))
                    .round(5)
                    .tolist(),
                    "peak_handle_n": round(t.max_load, 5),
                }
        if render:
            if any(not np.array_equal(frames[0], frame) for frame in frames[1:]):
                raise ValueError("Hidden inertia changed reset pixels")
            pixels[camera or "overhead"] = {
                "all_three_equal": True,
                "shape": list(frames[0].shape),
                "raw_rgb_sha256": hashlib.sha256(frames[0].tobytes()).hexdigest(),
            }
    if len(set(scenes.values())) != 3:
        raise ValueError("Expected distinct scene hashes")
    if any(v[0] != sensors["all_solid"][0] for v in sensors.values()):
        raise ValueError("Hidden inertia changed the public reset packet")
    differences = [
        i
        for i, (a, b) in enumerate(zip(sensors["diagonal"], sensors["opposite"], strict=True))
        if a != b
    ]
    return {
        "condition": "Seed 0 layout A, union filter. 29 pickup ticks then 12 pitch ticks.",
        "scene_sha256": scenes,
        "public_reset_equal": True,
        "first_different_twin_sensor_tick": differences[0] if differences else None,
        "reset_frames": pixels or None,
        "overhead_twin_pixels_changed_after_pitch": int(
            np.count_nonzero(np.any(after[0] != after[1], axis=2))
        )
        if render
        else None,
        "motion": motion,
    }


def audit(render=False):
    k = 0.4 * (1 - INNER_RATIO**5) / (1 - INNER_RATIO**3)
    return {
        "mujoco": mj.__version__,
        "configuration": {
            "mass_kg": 0.003,
            "radius_m": RADIUS,
            "shell_inner_ratio": INNER_RATIO,
            "shell_indices": SHELLS,
        },
        "ramp": {
            "condition": "Release at x=73.5 mm on fixed tray. Solid denotes one flat slab. Split and union have a seam at x=75 mm. Ideal reference ignores rolling losses.",
            "angle_rad": ANGLE,
            "ideal_solid_mm_s": round(9.81 * sin(ANGLE) * DURATION_MS / 1.4, 5),
            "ideal_shell_mm_s": round(9.81 * sin(ANGLE) * DURATION_MS / (1 + k), 5),
            "ideal_shell_solid_ratio": round(1.4 / (1 + k), 6),
            "runs": [
                {
                    "dt_ms": dt,
                    "pattern": name,
                    **{surface: ramp(name, surface, dt) for surface in ("solid", "split", "union")},
                }
                for dt in STEPS
                for name in SHELLS
            ],
        },
        "servo": servo(render),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--render", action="store_true")
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = audit(args.render)
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
