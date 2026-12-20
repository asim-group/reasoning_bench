"""Measure two recorded failure boundaries without changing either evaluation score."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.experiment import run

SOURCES = {163: "catch-variable-servo-002", 224: "catch-crossed-servo-001"}


class Trace:
    def __init__(self):
        self.boundary = None

    def __call__(self, t):
        ride = t.on_step
        if self.boundary is not None or not (t.error or ride.entry):
            return
        d, m, foot, cup = t.data, t.model, ride.payload, ride.cup
        loads = {"pads": 0.0, "carriage": 0.0}
        force = np.zeros(6)
        for i, contact in enumerate(d.contact):
            ids = m.geom_bodyid[contact.geom]
            if foot.id not in ids:
                continue
            mj.mj_contactForce(m, d, i, force)
            if cup.id in ids:
                loads["carriage"] += force[0]
            if 16 in m.geom_contype[contact.geom]:
                loads["pads"] += force[0]
        extent = abs(foot.xmat.reshape(3, 3)) @ [16, 16, 8]
        dx = (foot.xpos - cup.xpos)[:2] * 1000
        self.boundary = {
            "event": t.error or "entered",
            "step": t.used,
            "seconds": round(t.ticks * t.dt, 6),
            "cup_x_mm": round(float(cup.xpos[0] * 1000), 5),
            "cup_speed_mm_s": round(float(ride.speed[0] * 1000), 5),
            "foot_mm": (foot.xpos * 1000).round(5).tolist(),
            "foot_bottom_mm": round(float(foot.xpos[2] * 1000 - extent[2]), 5),
            "normal_load_n": {key: round(float(n), 5) for key, n in loads.items()},
            "rim_margin_mm": None
            if t.error == "blocked_carriage"
            else round(float(ride.clearance - max(abs(dx) + extent[:2])), 5),
        }


def measure(job):
    row, change, step = job
    seed = row["seed"]
    actions = [s["action"].copy() for s in row["trajectory"]]
    if change:
        if seed != 224 or len(actions) != 8 or actions[6][-1] != 760:
            raise ValueError("Unexpected trajectory for timing perturbation")
        actions[6][-1] += change
    trace = Trace()
    result = run(
        "moving-catch",
        seed,
        3,
        interface="servo",
        model="replay",
        actions=actions,
        dt=step,
        rgb=False,
        on_step=trace,
    )
    if not change and step == 0.002:
        for key in ("trajectory", "ride", "scene", "physics", "reason"):
            if row[key] != result[key]:
                raise ValueError(f"Nominal replay mismatch in {key}")
    if not trace.boundary or result["physics"]["external"] or result["physics"]["warnings"]:
        raise ValueError("No reliable boundary sample")
    return {
        "seed": seed,
        "integration_ms": result["integration_ms"],
        "action_7_change_ms": change,
        "commands_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
        "outcome": result["reason"],
        "boundary": trace.boundary,
        "landing": result["ride"]["landing"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=Path("docs/research/trials"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    jobs = []
    for seed, tag in SOURCES.items():
        row = json.loads(
            (args.trials / tag / f"moving-catch-{seed:04}" / "episode.json").read_bytes()
        )
        if row["seed"] != seed or row["interface"] != "servo" or row["level"] != 3:
            raise ValueError("Expected the archived level 3 direct-joint trials")
        for change in [0] if seed == 163 else [0, -10, -20, -30, -60, -120]:
            jobs.extend((row, change, dt) for dt in (0.002, 0.001))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream, ProcessPoolExecutor(2) as pool:
        report = {
            "scope": "Frozen Astra commands at the first rejection or entry. Shorter command 7 uses the same endpoints. The recorded trials contain no withdrawal after a miss. An entry alone earns no credit.",
            "runs": list(pool.map(measure, jobs)),
        }
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
