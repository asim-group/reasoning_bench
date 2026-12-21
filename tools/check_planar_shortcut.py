"""Audit whether cube roll in a calibrated wide view can replace the wrist turn.

Use the same MuJoCo renderer for the synthetic calibration fixtures and test
lifts. Only the reset and post-lift wide views are required. Use --height-mm 1
to raise the policy camera 1 mm without changing the calibration library.
"""

import argparse
import json
from contextlib import closing
from io import BytesIO
from pathlib import Path

import numpy as np
from lab.ballast_bridge import sensor_readings
from lab.core import Trial
from lab.experiment import picture, sense, servo_observation
from lab.pads import PadFeedback
from lab.scale_transfer import Transfer, build, instrument, load_case
from PIL import Image

from examples.scale_transfer import Planar, Policy

SEEDS = [*range(144, 152), *range(200, 216), *range(264, 272)]


def wide_view(t, elevation_mm=0):
    """Render a fresh MuJoCo exposure at the requested camera height."""
    mount = t.model.camera("top")
    z = mount.pos[2].item()
    try:
        mount.pos[2] = z + elevation_mm / 1000
        return np.asarray(Image.open(BytesIO(picture(t, "top"))))
    finally:
        mount.pos[2] = z


def patch(rgb):
    return rgb[340:420, 306:405].astype(float)


def readout(t):
    spec = sense(t)
    spec.pop("measurements")
    spec.update(servo_observation(t))
    spec.update(task="scale-transfer", prompt=t.design.prompt)
    return sensor_readings(spec, precision=t.design.precision_load_cell)


def lift(t, actor, elevation_mm=0):
    t.pads = PadFeedback(t.model, t.dt, moment_data=t.data)
    t.on_step = monitor = Transfer(t)
    for i in range(7):
        obs = readout(t)
        if i == 0:
            obs["rgb"] = wide_view(t, elevation_mm)
        t.act(actor.act(obs))
        if t.error:
            raise RuntimeError(f"Calibration lift failed with {t.error}")
    return monitor


def calibrate():
    """Generate an independent library at fixed X=2.75 mm and integer Y offsets."""
    library = {120: [], 200: []}
    for seed in (144, 208):
        for mass, entries in library.items():
            for magnitude in range(2, 7):
                for sign in (-1, 1):
                    y = sign * magnitude
                    spec = build(seed, 3)
                    spec.fixture_xml = instrument(240, mass, (2.75, y))
                    with closing(Trial(spec)) as t:
                        lift(t, Planar())
                        entries.append((patch(wide_view(t)), y))
    return library


def read_y(library, rgb, mass):
    observed = patch(rgb)
    return min((np.mean(np.abs(sample - observed)), y) for sample, y in library[mass])[1]


class OneView(Planar):
    """One airborne pad reading and the raised cube's appearance. No wrist probe."""

    def __init__(self, library):
        self.library = library
        super().__init__()

    def act(self, obs):
        if self.step == 7:
            reading = obs["pad_history"][-1]
            self.mass = self.estimate_mass(reading)
            if self.mass is None:
                return "stop"
            self.y = read_y(self.library, obs["rgb"], self.mass)
            self.lateral = 0.92 * self.y
            self.horizontal = 1000 * reading["moment_y_nm"] / (self.mass * 0.00981)
        return Policy.act(self, obs)


def evaluate(seed, library, elevation_mm):
    actor = OneView(library) if library is not None else Planar()
    with closing(Trial(build(seed, 3))) as t:
        monitor = lift(t, actor, elevation_mm)
        while t.used < t.budget and not t.error and not monitor.balanced:
            obs = readout(t)
            if t.used == 7:
                obs["rgb"] = wide_view(t, elevation_mm)
            cmd = actor.act(obs)
            if cmd == "stop":
                break
            t.act(cmd)
            monitor.wait_for_rest(t)
        mark, _, (_, y) = load_case(seed)
        return {
            "seed": seed,
            "commands": t.used,
            "reason": t.error or ("success" if monitor.balanced else "stopped"),
            "mark_mm": mark,
            "y_mm": y,
            "detected_mark_mm": actor.mark,
            "controller": "optical" if library is not None else "wrist",
            "commanded_y_correction_mm": float(-actor.lateral),
            "detected_y_mm": actor.y if library is not None else actor.lateral / 0.92,
            "height_change_mm": elevation_mm,
            "transfer": monitor.result(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--height-mm", type=float, default=0.0)
    parser.add_argument("--controller", choices=["wrist", "optical"], default="optical")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fixtures = calibrate() if args.controller == "optical" else None
    results = []
    for case in args.seeds:
        entry = evaluate(case, fixtures, args.height_mm)
        results.append(entry)
        print(case, entry["reason"], flush=True)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
