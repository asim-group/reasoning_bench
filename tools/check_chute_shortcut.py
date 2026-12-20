"""Replay a calibrated one-frame shortcut under two Moving Catch camera schedules.

The four image bins and transfer durations were fitted on seeds 128–131.
This tests whether the shortcut survives a schedule change on the same dynamics.
It does not measure transfer to unseen carriage speeds.
"""

import argparse
import json
from bisect import bisect_right
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import numpy as np
from lab import experiment
from lab.catalog import build

placement = run_path(str(Path(__file__).resolve().parents[1] / "examples/moving_catch.py"))[
    "placement"
]
GROUPS = {"free": 128, "fixed": 144, "fixed_scene_free": 144}
EDGES_PX = (-102, -97.5, -90)
TRANSFERS_MS = (4970, 2050, 3310, 1320)
HOLD_MS = 400
PORT_MM = 74
SETTINGS = {
    "level": 3,
    "model": "custom",
    "interface": "joints",
    "renderer": "mujoco",
    "camera_only": True,
    "rgb": True,
    "calls": 15,
    "dt": 0.002,
}


def left_edge(frame):
    """Median left edge of the blue front runner relative to image center."""
    height, width = frame.shape[:2]
    r, g, b = np.moveaxis(frame.astype(float), -1, 0)
    blue = (b > r + 25) & (b > g + 12)
    rows = np.flatnonzero(blue.sum(axis=1) > width / 12)
    if not len(rows):
        raise ValueError("The front runner is outside the calibrated view")
    band = blue[rows[-round(height / 50) :]]
    return float(np.median(band.argmax(axis=1))) - width / 2


class Shortcut:
    """Read the public anchors at reset and one front image after six commands."""

    def __init__(self):
        self.commands = []
        self.step = 0

    def act(self, obs):
        if self.step == 0:
            self.options = {k: obs[k] for k in ("waypoint_library", "waypoint_xyz_mm")}
            lift = self.options["waypoint_library"]["lift"]
            self.commands = [*lift, [*lift[-1][:-1], HOLD_MS]]
        if self.step == 6:
            self.edge = left_edge(obs["rgb_detail"])
            path = placement(self.options, PORT_MM)
            path[0][-1] = TRANSFERS_MS[bisect_right(EDGES_PX, self.edge)]
            self.commands.extend(path)
        if self.step == len(self.commands):
            return "stop"
        self.step += 1
        return self.commands[self.step - 1]


class Audit:
    """Keep camera metadata out of the controller's inputs."""

    def __init__(self):
        self.policy = Shortcut()

    def act(self, obs):
        if "measurements" in obs:
            raise ValueError("Unexpected object telemetry")
        step = self.policy.step
        if step == 0:
            return self.policy.act({k: obs[k] for k in ("waypoint_library", "waypoint_xyz_mm")})
        if step == 6:
            self.labels = {
                k: obs[k] for k in ("camera_step", "camera_frozen", "exposure_clock") if k in obs
            }
            self.image_hash = sha256(obs["rgb_detail"].tobytes()).hexdigest()
            return self.policy.act({"rgb_detail": obs["rgb_detail"]})
        return self.policy.act({})


def without_fixed_exposures(*args, **kwargs):
    """Keep the new ruler, physics and motor commands. Change only sampling."""
    design = build(*args, **kwargs)
    if not design.exposure_times:
        raise ValueError("This control requires a scene with scheduled exposures")
    design.exposure_times = ()
    return design


def trial(seed):
    actor = Audit()
    result = experiment.run("moving-catch", seed, policy=actor, **SETTINGS)
    if result["physics"]["warnings"] or result["physics"]["external"]:
        raise ValueError(f"Invalid physics on seed {seed}")
    commands = actor.policy.commands
    if len(commands) != 9 or result["integration_ms"] != 0.5:
        raise ValueError(f"Unexpected trajectory or integration step on seed {seed}")
    return {
        "seed": seed,
        "scene_sha256": result["scene"],
        **actor.labels,
        "front_rgb_sha256": actor.image_hash,
        "edge_px": actor.policy.edge,
        "transfer_ms": commands[6][-1],
        "plan_sha256": sha256(json.dumps(commands).encode()).hexdigest(),
        "outcome": result["reason"],
    }


def audit(protocol):
    report = {
        "task": "moving-catch",
        "settings": SETTINGS,
        "integration_ms": 0.5,
        "calibration_seeds": [128, 129, 130, 131],
        "hold_ms": HOLD_MS,
        "port_x_mm": PORT_MM,
        "thresholds_px": EDGES_PX,
        "transfers_ms": TRANSFERS_MS,
        "image_input": "Only rgb_detail after command 6. Hash of decoded RGB bytes.",
        "camera_labels": "After command 6. The controller does not receive these labels.",
        "fixed_scene_free": "Seeds 144–147 with only exposure_times changed to ().",
        "protocols": {},
    }
    for name, start in GROUPS.items():
        if protocol not in (name, "all"):
            continue
        control = name == "fixed_scene_free"
        with (
            patch.object(experiment, "build", without_fixed_exposures) if control else nullcontext()
        ):
            rows = [trial(i) for i in range(start, start + 4)]
        if any(("exposure_clock" in row) != (name == "fixed") for row in rows):
            raise ValueError(f"Unexpected camera timing in {name}")
        report["protocols"][name] = {
            "solved": sum(r["outcome"] == "success" for r in rows),
            "distinct_inputs": len({r["front_rgb_sha256"] for r in rows}),
            "trials": rows,
        }
    if protocol == "all":
        fixed = report["protocols"]["fixed"]["trials"]
        control = report["protocols"]["fixed_scene_free"]["trials"]
        if any(a["scene_sha256"] != b["scene_sha256"] for a, b in zip(fixed, control, strict=True)):
            raise ValueError("Scene changed in the timing control")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("all", *GROUPS), default="all")
    parser.add_argument("--out", type=Path, help="Write JSON to a new file instead of stdout")
    args = parser.parse_args()
    data = json.dumps(audit(args.protocol), indent=2, allow_nan=False, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as output:
            print(data, file=output)
    else:
        print(data)
