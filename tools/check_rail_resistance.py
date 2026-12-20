"""Measure dry friction and track inclination sensitivity in Moving Catch.

Run python tools/check_rail_resistance.py --out runs/rail-resistance.json.
The controls are the longest and fastest nominal level 3 transfers by duration
and entry speed, respectively, in the variable-port audit. Keep their nine motor
commands frozen, then change only command seven's duration on the dry track.
The incline checks rotate gravity in the rig frame after standard reset and
before the first motor command. Positive angles accelerate the cup down +X.
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab import catch_transfer as transfer
from lab.core import Trial
from lab.experiment import joint_library, run
from lab.moving_catch import build

CONTROLS = (183, 206)
SLIDES = ("travel", "dashpot", "second_dashpot")
LOSSES_N = (0.010, 0.002, 0.002)


def reference(seed, losses):
    design = build("moving-catch", seed, 3)
    with closing(Trial(design)) as t:
        ids = [t.model.joint(key).dofadr[0] for key in SLIDES]
        if not np.allclose(t.model.dof_frictionloss[ids], losses):
            raise ValueError(f"Unexpected dry friction at seed {seed}")
        library = joint_library(t, privileged=True)
        return [v for skill in design.reference for v in library[skill]]


class Probe:
    def __init__(self, incline, port):
        self.incline = incline
        self.port = port
        self.before_lift = self.offset = self.margin = self.coast = None

    def begin(self, slug, index, trial):
        self.trial = trial
        if self.incline:
            gravity = trial.model.opt.gravity
            angle = math.radians(self.incline)
            gravity[:] = np.linalg.norm(gravity) * np.array([math.sin(angle), 0, -math.cos(angle)])

    def action(self, i, command):
        if i == 5:
            d = self.trial.data
            self.before_lift = [round(float(1000 * d.joint(s).qpos[0]), 5) for s in SLIDES]

    def frame(self, trial):
        pass

    def step(self, t):
        # The grader only records accepted entries. Also measure rejected descents.
        ride = t.on_step
        if self.offset is None and (ride.entry or t.error == "missed_cup"):
            self.offset = round(float(1000 * ride.cup.xpos[0] - self.port), 5)
            extent = abs(ride.payload.xmat.reshape(3, 3)[:2]) @ [16, 16, 8]
            delta = 1000 * abs(ride.payload.xpos[:2] - ride.cup.xpos[:2])
            self.margin = round(float(ride.clearance - max(delta + extent)), 5)

    def end(self, t, result):
        del self.trial
        if result["success"]:
            self.coast = True
            for _ in range(round(0.25 / t.dt)):
                t._step()
                if not t.success() or t.arm.tip(t.data)[2] < 0.165:
                    self.coast = False
                    break


def measure(seed, actions, dt, incline):
    probe = Probe(incline, transfer.settings(seed)[2])
    r = run(
        "moving-catch",
        seed,
        3,
        dt=dt,
        interface="joints",
        actions=actions,
        viewer=probe,
        on_step=probe.step,
        rgb=False,
    )
    executed = [s["action"] for s in r["trajectory"]]
    if executed != actions[: len(executed)] or r["integration_ms"] != 250 * dt:
        raise ValueError("Frozen command stream or integration step changed")
    p = r["physics"]
    invalid = [
        key
        for key, value in {
            "warnings": p["warnings"],
            "external": p["external"],
            "invalid_physics": r["reason"] == "invalid_physics",
            "speed": p["peak_speed_ratio"] > 1,
            "penetration": p["penetration_mm"] >= 3,
        }.items()
        if value
    ]
    return {
        "integration_ms": r["integration_ms"],
        "outcome": r["reason"],
        "invalid": invalid,
        "executed": len(executed),
        "pre_lift_mm": probe.before_lift,
        "cup_minus_port_mm": probe.offset,
        "rim_margin_mm": probe.margin,
        "peak_penetration_mm": p["penetration_mm"],
        "extra_coast": probe.coast,
    }


def audit(control):
    dry = transfer.RESISTANCE_START + transfer.RESISTANCE_SOURCES.index(control)
    settings = transfer.settings(control)
    if transfer.settings(dry) != settings:
        raise ValueError("The two tracks must share the same port and viscous drag")
    frozen = reference(control, (0, 0, 0))
    retimed = [action.copy() for action in frozen]
    retimed[6][-1] = transfer.reference_ms(*settings, resistance=True)
    if retimed != reference(dry, LOSSES_N):
        raise ValueError("Dry reference differs beyond the analytical timing correction")
    rows = []
    for label, seed, angle, actions in (
        ("level", control, 0, frozen),
        ("dry", dry, 0, frozen),
        ("dry_retimed", dry, 0, retimed),
        ("uphill", control, -0.10, frozen),
        ("downhill", control, 0.10, frozen),
    ):
        rows.append(
            {
                "condition": label,
                "seed": seed,
                "inclination_deg": angle,
                "transfer_ms": actions[6][-1],
                "commands_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
                "runs": [measure(seed, actions, dt, angle) for dt in (0.002, 0.001)],
            }
        )
    return {"control": control, "dry": dry, "port_mm": settings[2], "cases": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new file")
    with ProcessPoolExecutor(2) as pool:
        groups = list(pool.map(audit, CONTROLS))
    info = {
        "scope": "Level 3 reference sensitivity. Forces and angles are hypothetical stress tests.",
        "mujoco": mj.__version__,
        "slides": SLIDES,
        "dry_friction_n": LOSSES_N,
        "inclination": "Gravity rotates after the standard reset. Positive is downhill along +X.",
        "measurements": (
            "Pre-lift slide displacements follow slide order. Cup offset and signed fit margin "
            "are measured at rim crossing. Extra 250 ms coast is checked only after success."
        ),
        "groups": groups,
    }
    encoded = json.dumps(info, allow_nan=False, indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        print(encoded, file=stream)
    for group in groups:
        for case in group["cases"]:
            print(case["seed"], case["condition"], [r["outcome"] for r in case["runs"]])
