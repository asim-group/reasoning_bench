"""Audit variable-port Moving Catch with a fixed numeric replay at half the timestep.

Run python tools/check_port_physics.py --out runs/port-physics.json from the checkout.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab import catch_transfer as transfer
from lab.experiment import run
from lab.moving_catch import Y


class Motion:
    """Observe the rig at integration rate, including passage through the lid."""

    def __init__(self, port):
        self.port = port
        self.liner = 0.0
        self.clearance = float("inf")
        self.entry = self.crossing = self.landing = None
        self.coast = False

    def begin(self, slug, index, trial):
        self.trial = trial
        self.cup = trial.data.body("carriage").xpos
        self.foot = trial.data.body("latch")
        self.center = np.array([self.port, Y])
        self.half_size = np.array([16, 16, 8])

    def action(self, i, action):
        if i == 7:
            t = self.trial
            del self.trial  # Release the observer's back-reference to the MuJoCo trial.
            self.start_ms = (t.ticks - t.on_step.trigger) * t.dt * 1000

    def frame(self, trial):
        pass

    def step(self, t):
        if t.used < 7:
            return
        ride = t.on_step
        ms = (t.ticks - ride.trigger) * t.dt * 1000
        if self.crossing is None and self.cup[0] * 1000 >= self.port:
            self.crossing = ms
        if self.entry is None and ride.entry:
            self.entry = ms
        if self.landing is None and ride.landing:
            self.landing = ms
        if self.landing is None and self.foot.xpos[2] < 0.060:
            # Conservative projected box of the entire foot when it overlaps the lid.
            extent = abs(self.foot.xmat.reshape(3, 3)) @ self.half_size
            p = self.foot.xpos * 1000
            if p[2] - extent[2] <= 49 and p[2] + extent[2] >= 43:
                offset = abs(p[:2] - self.center)
                self.clearance = min(self.clearance, 18 - max(offset + extent[:2]))
        if self.entry is not None and ms <= self.entry + 100:
            for contact in t.data.contact:
                if ride.floor in contact.geom and self.foot.id in t.model.geom_bodyid[contact.geom]:
                    self.liner = max(self.liner, -contact.dist * 1000)

    def end(self, t, result):
        # The runner has already saved the score and performed its own 250 ms hold.
        if not result["success"]:
            return
        x = self.cup[0]
        for _ in range(round(0.25 / t.dt)):
            t._step()
            if not t.success() or t.arm.tip(t.data)[2] < 0.165:
                return
        self.coast = True
        self.advance = (self.cup[0] - x) * 1000


def measure(seed, dt, actions=None):
    port = transfer.settings(seed)[2]
    probe = Motion(port)
    result = run(
        "moving-catch",
        seed,
        3,
        dt=dt,
        interface="joints",
        rgb=False,
        actions=actions,
        viewer=probe,
        on_step=probe.step,
    )
    if result["integration_ms"] != 250 * dt:
        raise ValueError(f"Unexpected integration step at seed {seed}")
    physics = result["physics"]
    if physics["warnings"] or physics["external"] or not probe.coast:
        raise ValueError(
            f"Seed {seed}, dt={dt}, {result['reason']}, coast={probe.coast}, {physics}"
        )
    stream = [r["action"] for r in result["trajectory"]]
    if actions is not None and stream != actions:
        raise ValueError(f"Seed {seed} did not replay the entire frozen trajectory")
    if len(stream) != 9 or not 100 <= stream[6][-1] < 5000 or not 0 < probe.liner < 3:
        raise ValueError(f"Unexpected transfer or liner compression at seed {seed}")
    ride = result["ride"]
    metrics = {
        "transfer_start_ms": probe.start_ms,
        "entry_ms": probe.entry,
        "center_crossing_ms": probe.crossing,
        "landing_ms": probe.landing,
        "cup_minus_port_mm": ride["entry"]["cup_x_mm"] - port,
        "cup_margin_mm": ride["entry"]["margin_mm"],
        "port_margin_mm": probe.clearance,
        "entry_speed_mm_s": ride["entry"]["speed_mm_s"],
        "liner_mm": probe.liner,
        "peak_deck_n": ride["peak_deck_n"],
        "coast_mm": probe.advance,
    }
    return stream, {k: round(float(v), 5) for k, v in metrics.items()}


def pair(seed):
    actions, a = measure(seed, 0.002)
    _, b = measure(seed, 0.001, actions)
    return {
        "seed": seed,
        "port_mm": transfer.settings(seed)[2],
        "transfer_ms": actions[6][-1],
        "commands_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
        **{k: [a[k], b[k]] for k in a},
    }


def summarize(rows):
    stats = {}
    for key in (
        "transfer_ms",
        "center_crossing_ms",
        "cup_margin_mm",
        "port_margin_mm",
        "entry_speed_mm_s",
        "liner_mm",
        "peak_deck_n",
        "coast_mm",
    ):
        values = [v for r in rows for v in ([r[key]] if key == "transfer_ms" else r[key])]
        stats[key] = [min(values), max(values)]
    errors = [(abs(v), r["seed"], i) for r in rows for i, v in enumerate(r["cup_minus_port_mm"])]
    worst, seed, i = max(errors)
    steps = [0.5, 0.25]
    return {
        "scope": "Level 3 private reference followed by identical joint replay. No policy scores.",
        "mujoco": mj.__version__,
        "integration_ms": steps,
        "units": "Paired measurements follow integration_ms order. Event times start at the trigger.",
        "definitions": (
            "Cup offset and margin at rim entry. Port margin uses projected foot extents "
            "during descent through the lid. Liner overlap peaks in the first 100 ms from entry."
        ),
        "success_and_extra_250ms_coast": len(rows) * 2,
        "worst_abs_cup_minus_port_mm": {"value": worst, "seed": seed, "integration_ms": steps[i]},
        "max_entry_shift_mm": round(
            max(abs(a - b) for a, b in (r["cup_minus_port_mm"] for r in rows)), 5
        ),
        "max_entry_timing_error_ms": round(
            max(
                abs(entered - crossed)
                for r in rows
                for entered, crossed in zip(r["entry_ms"], r["center_crossing_ms"], strict=True)
            ),
            5,
        ),
        "ranges": stats,
        "cases": rows,
    }


def encode(report):
    header = {k: v for k, v in report.items() if k != "cases"}
    head = json.dumps(header, indent=2, allow_nan=False).removesuffix("\n}")
    body = ",\n    ".join(json.dumps(r, allow_nan=False) for r in report["cases"])
    return head + ',\n  "cases": [\n    ' + body + "\n  ]\n}\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--crossed", action="store_true", help="Audit seeds 224–231")
    group.add_argument("--resistance", action="store_true", help="Audit seeds 240–247")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new file")
    seeds = range(transfer.START, transfer.STOP)
    if args.crossed:
        seeds = range(transfer.STOP, transfer.STOP + len(transfer.CROSSED))
    if args.resistance:
        start = transfer.RESISTANCE_START
        seeds = range(start, start + len(transfer.RESISTANCE_SOURCES))
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(pair, seeds))
    report = summarize(rows)
    text = encode(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(text)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, allow_nan=False))
