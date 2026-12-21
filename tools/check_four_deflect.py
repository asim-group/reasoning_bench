"""Measure access to the guarded seats and isolate one physical detour.

    python -m tools.check_four_deflect --out runs/deflect-physics.json

The diagnostic starts one sphere at center and three over their own seats.
A privileged controller uses simulator positions and velocities to establish
physical feasibility. It receives no images. This is not a benchmark score.
"""

import argparse
import hashlib
import itertools
import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
from four_marbles.guards import BOXES, guards
from four_marbles.layout import SUITES
from four_marbles.servo import FourServoTrial
from four_marbles.stagger import deflect

from examples.servo_marble import CARRY, HOME, PITCH, ROLL, pickup
from reasoning_bench.robots import select_robot

BUDGET = 200


def route(center, normal, tangent):
    """Go around the side further from the nearest rail, then reverse toward the seat."""
    axis = np.argmax(abs(normal))
    side = -np.sign(normal[axis] * tangent[axis])
    return np.array(
        [
            [0.0, 0.0],
            center - 37 * normal + side * 35 * tangent,
            center + 19 * normal + side * 35 * tangent,
            center + 19 * normal,
            center,
        ]
    )


def guard_gap(layout, points):
    gaps = []
    for _, center, n, t in guards(layout):
        local = (points - center) @ np.column_stack((n, t))
        for _, x, y, w, length in BOXES:
            delta = np.maximum(abs(local - [x, y]) - [w / 2, length / 2], 0)
            gaps.append(np.linalg.norm(delta, axis=1).min() - 6)
    return float(min(gaps))


def geometry():
    records = []
    for seed in (*SUITES["dev"], *SUITES["test"]):
        for layout in deflect(seed):
            for i, p, n, t in guards(layout):
                path = route(p, n, t)
                # With <=0.5 mm between samples, every center on the
                # polyline is within 0.25 mm of a sample.
                pts = np.concatenate(
                    [
                        np.linspace(a, b, int(np.ceil(2 * np.linalg.norm(a - b))) + 1)
                        for a, b in itertools.pairwise(path)
                    ]
                )
                others = np.delete(np.asarray(layout.pockets) * 1000, i, axis=0)
                direct = np.linspace([0, 0], p, 201)
                if guard_gap(layout, direct) >= 0:
                    raise ValueError("Unobstructed direct approach")
                records.append(
                    {
                        "rail": 106.5 - 6 - abs(pts).max() - 0.25,
                        "guard": guard_gap(layout, pts) - 0.25,
                        "other_seated_balls": np.linalg.norm(pts[:, None] - others, axis=2).min()
                        - 12
                        - 0.25,
                        "reset_to_guard": guard_gap(layout, np.asarray(layout.marbles) * 1000),
                    }
                )
    return {
        "blocked_direct_paths": len(records),
        "min_clearance_mm": {
            k: round(float(min(row[k] for row in records)), 5) for k in records[0]
        },
    }


def _limit(x, bound):
    return x * min(1.0, bound / max(1e-12, np.linalg.norm(x)))


class Probe(FourServoTrial):
    def prepare(self, index, dt_ms):
        self.free = index
        self.fixed = np.arange(4) != index
        self.factor = round(1 / dt_ms)
        self.model.opt.timestep = dt_ms / 1000
        self.wrenches = np.zeros((10 * self.factor, 2, 6))
        self.contacts = {}
        self.names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.force = np.empty(6)
        self.guard_force = self.drift = 0.0
        self.retained = 3

    def _integrate(self):
        for _ in range(self.factor):
            super()._integrate()
            for j, c in enumerate(self.data.contact):
                a, b = self.names[c.geom1], self.names[c.geom2]
                for name in (a, b):
                    if name.startswith(("guard_", "wall_")) or (
                        a.startswith("marble_") and b.startswith("marble_")
                    ):
                        self.contacts.setdefault(name, round(self.data.time * 1000, 3))
                    if name.startswith("guard_"):
                        mj.mj_contactForce(self.model, self.data, j, self.force)
                        self.guard_force = max(self.guard_force, float(self.force[0]))

    def _evaluate(self, raised):
        super()._evaluate(raised)
        if self.steps > 29:
            displacement = (self.local[:, :2] - self._pockets)[self.fixed]
            self.drift = max(self.drift, float(np.linalg.norm(displacement, axis=1).max()))
            self.retained = min(self.retained, int(self._occupied[self.fixed].sum()))


def witness(pattern, detour, *, frozen=None):
    """The refined run reuses all nominal increments and the same 10 s budget."""
    _, arm = select_robot("so101", task="four-marbles")
    template = deflect(0)[0]
    index, p, n, t = next(guards(template))
    path = route(p, n, t) if detour else np.array([[0, 0], p])
    starts = list(template.pockets)
    starts[index] = (0.0, 0.0)
    layout = replace(template, marbles=tuple(starts))
    dt_ms = 1 if frozen is None else 0.5
    with closing(Probe(layout, arm=arm, wrist_sensors=True, pattern=pattern)) as trial:
        trial.prepare(index, dt_ms)
        tilt = np.zeros(2)
        last = HOME.copy()
        goal = 1
        commands = []
        for step in range(BUDGET):
            if frozen is None:
                if step < 29:
                    q = pickup(step)
                else:
                    pos = trial.local[index, :2] * 1000
                    vel = trial.velocity[index] * 1000
                    if (
                        goal < len(path) - 1
                        and np.linalg.norm(path[goal] - pos) < 2.5
                        and np.linalg.norm(vel) < 10
                    ):
                        goal += 1
                    desired = _limit((path[goal] - pos) * 2.15, 32 if goal == len(path) - 1 else 60)
                    ask = _limit(5 * (desired - vel) * 0.001 / 7, 0.020)
                    if goal == len(path) - 1 and max(abs(p - pos)) < 11.5:
                        ask = np.zeros(2)
                    tilt += _limit(ask - tilt, 0.007)
                    q = CARRY + PITCH * tilt[0] - ROLL * tilt[1]
                action = [1, 1, *(q - last).tolist()]
                last = q
            else:
                action = frozen[step]
            trial.step(action)
            commands.append(action)
            if trial.done:
                break
        # The predefined tail keeps targets fixed. This permits small changes
        # in settling time at finer resolution without a second controller.
        if frozen is None:
            commands.extend([[0] * 12 for _ in range(BUDGET - len(commands))])
        else:
            commands = frozen
        if trial.data.warning.number.any() or not np.isfinite(trial.data.qpos).all():
            raise ValueError("Invalid trial dynamics")
        result = {
            "dt_ms": dt_ms,
            "pattern": pattern,
            "free_ball": index,
            "path_mm": path.round(4).tolist(),
            "commands_sha256": hashlib.sha256(
                np.asarray(commands, dtype="<f8").tobytes()
            ).hexdigest(),
            "outcome": trial.reason or "time_limit",
            "end_ms": round(trial.data.time * 1000),
            "hold_ms": trial.dwell,
            "final_xy_mm": (trial.local[index, :2] * 1000).round(5).tolist(),
            "final_seated": trial.occupied(),
            "min_others_seated": trial.retained,
            "max_other_drift_mm": round(trial.drift * 1000, 5),
            "first_contacts_ms": trial.contacts,
            "peak_guard_n": round(trial.guard_force, 6),
            "peak_handle_n": round(trial.max_load, 6),
            "peak_moment_nm": round(trial.max_moment, 6),
        }
        return result, commands


def audit():
    rows = []
    for pattern in ("diagonal", "opposite"):
        for detour in (False, True):
            nominal, commands = witness(pattern, detour)
            fine, _ = witness(pattern, detour, frozen=commands)
            rows.extend([nominal, fine])
    return {
        "scope": "Single-pocket physical witness with privileged feedback and diagnostic initial positions. No benchmark scores.",
        "conditions": "Deflect seed 0-A. Three balls above their own seats and one at center. 29 pickup ticks, then direct or detour. The complete 10 s motor stream includes a fixed-target tail after early completion. Half steps reuse that stream without feedback at 1 kHz target interpolation and evaluation.",
        "mujoco": mj.__version__,
        "geometry": geometry(),
        "runs": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = audit()
    with args.out.open("x") as stream:
        print(json.dumps(data, indent=2, allow_nan=False), file=stream)
