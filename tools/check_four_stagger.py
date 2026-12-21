"""Audit the physical openings and tilt response of the staggered Four Marbles tray.

    python -m tools.check_four_stagger --out runs/four-stagger-physics.json

Diagnostic initial positions isolate ingress and release. A separate control
changes only pocket depth. These are not scored episodes from the benchmark.
The SO-101 command stream is fixed before each run. Half steps keep the same
1 ms actuator-target interpolation and grading clock as the nominal trial.
"""

import argparse
import json
from contextlib import closing
from dataclasses import replace
from functools import lru_cache
from math import cos, degrees, pi, sin
from pathlib import Path

import mujoco as mj
import numpy as np
from four_marbles.layout import DEPTH, WIDE_HALF_WIDTH, cases
from four_marbles.scene import EDGE, HALF_WIDTH, xml
from four_marbles.servo import FourServoTrial
from four_marbles.stagger import pair, shallow
from marble_maze.scene import RADIUS

from examples.servo_marble import CARRY, HOME, PITCH, ROLL, pickup
from reasoning_bench.robots import select_robot


def geometry(layout):
    """Check all coplanar boxes, four empty squares and the slopes in the compiled model."""
    m = mj.MjModel.from_xml_string(xml(layout))
    ids = [i for i in range(m.ngeom) if m.geom(i).name.startswith("deck_")]
    centers = np.asarray(layout.pockets)
    h = WIDE_HALF_WIDTH if layout.shallow_pair else HALF_WIDTH
    # The 15 deck faces and four reserved squares must form a partition.
    x = np.vstack((m.geom_pos[ids, :2], centers))
    size = np.vstack((m.geom_size[ids, :2], np.full_like(centers, h)))
    overlap = size[:, None] + size - abs(x[:, None] - x)
    if (
        len(ids) != 15
        or np.any(abs(x) + size > EDGE + 1e-10)
        or np.any(np.triu(overlap.min(axis=2) > 1e-10, k=1))
        or abs(size.prod(axis=1).sum() - EDGE**2) > 1e-12
        or np.any(abs(m.geom_pos[ids, 2] + m.geom_size[ids, 2]) > 1e-12)
    ):
        raise ValueError("The four openings and flat deck do not partition the tray")
    errors = []
    for i, center in enumerate(centers):
        for axis in (0, 1):
            for side in (-1, 1):
                g = m.geom(f"socket_{i}_{axis}_{side}")
                rot = np.empty(9)
                mj.mju_quat2Mat(rot, g.quat)
                for rim in (False, True):
                    point = np.array([0.0, 0.0, g.size[2]])
                    point[axis] = side * g.size[axis] * (1 if rim else -1)
                    target = np.array([*center, 0 if rim else -layout.depths()[i]])
                    if rim:
                        target[axis] += side * h
                    errors.append(np.linalg.norm(g.pos + rot.reshape(3, 3) @ point - target))
                errors.append(abs(g.size[1 - axis] - h))
    rail = min(
        abs(m.geom(f"wall_{i}").pos[i % 2]) - m.geom(f"wall_{i}").size[i % 2] for i in range(4)
    )
    return {
        "max_facet_error_nm": round(float(max(errors) * 1e9), 6),
        "min_wall_gap_mm": round(float(1000 * (rail - h - RADIUS - abs(centers).max())), 5),
    }


@lru_cache(maxsize=1)
def _arms():
    return select_robot("so101", task="four-marbles")[1]


def commands(angle, amplitude, ingress):
    """Lift, ramp up, hold, ramp down. Ingress includes an additional level wait."""
    axis = cos(angle) * PITCH - sin(angle) * ROLL
    ramp, duration = (4, 12) if ingress else (6, 20)
    targets = [pickup(i) for i in range(29)]
    for j in range(1, duration + 1):
        fraction = min(1.0, j / ramp, (duration - j) / ramp)
        targets.append(CARRY + axis * (amplitude * fraction))
    if ingress:
        targets.extend([CARRY] * 60)
    return [[1, 1, *delta.tolist()] for delta in np.diff([HOME, *targets], axis=0)]


class _Probe(FourServoTrial):
    """Observe contacts at MuJoCo substeps and exits at the normal evaluation cadence."""

    def prepare(self, dt_ms):
        self.substeps = round(1 / dt_ms)
        self.model.opt.timestep = dt_ms / 1000
        self.wrenches = np.zeros((10 * self.substeps, 2, 6))
        self.walls = {self.model.geom(f"wall_{i}").id for i in range(4)}
        self.spheres = {self.model.geom(f"marble_{i}").id for i in range(4)}
        self.wall_ms = self.pair_ms = None
        self.left = [None] * 4

    def _integrate(self):
        for _ in range(self.substeps):
            super()._integrate()
            for c in self.data.contact:
                if self.wall_ms is None and (c.geom1 in self.walls or c.geom2 in self.walls):
                    self.wall_ms = round(1000 * self.data.time, 3)
                if self.pair_ms is None and c.geom1 in self.spheres and c.geom2 in self.spheres:
                    self.pair_ms = round(1000 * self.data.time, 3)

    def _evaluate(self, raised):
        super()._evaluate(raised)
        if self.steps <= 29:
            return
        inside = abs(self.local[:, :2] - self._pockets).max(axis=1) <= self.mouth
        for i, within in enumerate(inside):
            if within and self.left[i] is None:
                self.left[i] = 0
            elif not within and self.left[i] == 0:
                self.left[i] = round(1000 * self.data.time)


def pulse(layout, angle, amplitude, dt_ms, *, pattern=None, ingress=False):
    """Start four balls near their own openings, or three in seats and one uphill."""
    if dt_ms not in (1, 0.5):
        raise ValueError("Expected 1 or 0.5 ms")
    direction = np.array([cos(angle), sin(angle)])
    h = WIDE_HALF_WIDTH if layout.shallow_pair else HALF_WIDTH
    if ingress:
        starts = np.asarray(layout.pockets) - (h + 0.003) * direction
    else:
        starts = [*layout.pockets[:3], -0.055 * direction]
    trial_layout = replace(layout, marbles=tuple(tuple(row) for row in starts))
    controls = commands(angle, amplitude, ingress)
    with closing(_Probe(trial_layout, arm=_arms(), wrist_sensors=True, pattern=pattern)) as t:
        t.mouth = h
        t.prepare(dt_ms)
        peak = 0.0
        for tick, action in enumerate(controls, 1):
            t.step(action)
            if tick == 29 and (not t.lifted or sum(t.occupied()) != (0 if ingress else 3)):
                raise ValueError("Unexpected seating before the pulse")
            if tick > 29:
                peak = max(peak, float(np.linalg.norm(t.proprio()[3:5])))
            if t.done:
                break
        if t.data.warning.number.any() or not np.isfinite(t.data.qpos).all():
            raise ValueError("Invalid trial dynamics")
        exits = t.left if ingress else t.left[:3]
        return {
            "dt_ms": dt_ms,
            "test": "ingress" if ingress else "retention",
            "pattern": pattern or "all_solid",
            "depths_mm": [round(1000 * v, 5) for v in layout.depths()],
            "width_mm": round(2000 * h, 5),
            "bearing_deg": round(degrees(angle)),
            "request_rad": amplitude,
            "peak_slope_rad": round(peak, 6),
            "first_exit_ms": [x or None for x in exits],
            "wall_ms": t.wall_ms,
            "ball_pair_ms": t.pair_ms,
            "end_ms": round(1000 * t.data.time),
            "end_seated": sum(t.occupied()),
            "hold_ms": t.dwell,
            "reason": t.reason or "pulse_complete",
            "peak_handle_n": round(t.max_load, 5),
        }


def audit():
    layout = pair(0)[0]
    wide = shallow(0)[0]
    checks = {}
    for mode in ("stagger", "shallow"):
        results = [geometry(c.layout) for split in ("dev", "test") for c in cases(split, maze=mode)]
        checks[mode] = {
            "layouts": len(results),
            "max_facet_error_nm": max(c["max_facet_error_nm"] for c in results),
            "min_wall_gap_mm": min(c["min_wall_gap_mm"] for c in results),
        }
    rows = []
    for dt in (1, 0.5):
        for angle in (0, pi / 4, pi / 2):
            for magnitude in (0.025, 0.045, 0.080):
                rows.append(pulse(layout, angle, magnitude, dt))
            rows.append(pulse(replace(layout, depth=DEPTH), angle, 0.080, dt))
        for magnitude in (0.010, 0.018):
            rows.append(pulse(layout, 0, magnitude, dt, pattern="diagonal", ingress=True))
        for angle in (0, pi / 4):
            for magnitude in (0.024, 0.031, 0.045, 0.060):
                rows.append(pulse(wide, angle, magnitude, dt))
    return {
        "scope": "Physical checks on the SO-101 rig with diagnostic starts. No benchmark scores.",
        "mujoco": mj.__version__,
        "geometry": checks,
        "pulse_layout": "fs-0000-A and fh-0000-A use the same positions. The 1.1 mm control keeps the 18 mm openings. The 26 mm variant has two depths.",
        "retention": "Three marbles start over seats 0..2, one 55 mm uphill from the center. Lift for 1450 ms, ramp up over 300 ms, hold 400 ms and ramp down over 300 ms.",
        "ingress": "All four start 12 mm left of their own pocket. Shells at indices 0 and 2. Same lift, 200 ms up, 200 ms hold, 200 ms down, then 3 seconds level or until completion.",
        "observations": "Times from reset. Exit means the sphere center left its square after entering. Null means no observed event. The normal dwell test is evaluated every millisecond. Wall and ball-pair contacts sampled at every MuJoCo substep.",
        "runs": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = audit()
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
