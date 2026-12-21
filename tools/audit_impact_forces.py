"""Audit Deflect solver impulses, force sampling and handle sensors offline.

    python -m tools.audit_impact_forces
    python -m tools.audit_impact_forces --all --full --out forces.json

Replay the archived development actions without rendering or changing physics.
The solver peak covers every contact point at each MuJoCo integration step.
It is a simulation estimate. The official peak_force_n comes from mj_forward
after each millisecond. Its rectangular integral here is a diagnostic only.

A strike is a run of contact between a marble and a guard, wall or another
marble. Brief gaps in resting contact can create many such runs. We report
the three largest by solver peak. Temporal overlap with a trailing 10 ms
wrench window does not imply the wrist can detect a given strike. Those
transducers measure the handle reaction. The separate public wrist_load_n
channel samples instantaneous vertical force at each 50 ms observation.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from four_marbles.servo import FourServoTrial
from marble_maze.control import sensor_readings

from reasoning_bench.report import read_run

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/research/trials/four-impact-window-001"


def strikes(contacts):
    """Compare sampling phases on the *same* trajectory, with N ms = mN s.

    Each row covers a millisecond. Columns 0..7 hold the applied force at
    125 us intervals, held constant during ordinary 1 ms steps. Each phase
    estimates a 1 kHz instrument reading at one of these offsets. Column 8
    holds the 1 kHz forward recomputation at the same time as column 0.
    Group consecutive occupied milliseconds for each guard, wall or ball pair.
    """
    events = []
    for pair, bins in contacts.items():
        times = np.array(sorted(bins))
        for group in np.split(times, np.flatnonzero(np.diff(times) > 1) + 1):
            values = np.stack([bins[i] for i in group])
            solver, post = values[:, :8], values[:, 8]
            row, phase = np.unravel_index(solver.argmax(), solver.shape)
            events.append(
                {
                    "pair": list(pair),
                    "at_ms": float(group[row] + phase / 8) if solver.max() else None,
                    "solver_n": round(float(solver.max()), 7),
                    "forward_n": round(float(post.max()), 7),
                    "solver_mns": round(float(solver.sum() / 8), 7),
                    "forward_mns": round(float(post.sum()), 7),
                    "phase_n": solver.max(axis=0).round(7).tolist(),
                    "phase_mns": solver.sum(axis=0).round(7).tolist(),
                }
            )
    return sorted(events, key=lambda x: -x["solver_n"])


def handle_wrench(t):
    """Project each weld onto the tray's free joint, then shift to its handle."""
    d = t.data
    out = np.zeros((2, 6))
    jac = d.efc_J.reshape(-1, t.model.nv)[:, :6]
    for i, grip in enumerate(t.grips):
        rows = (d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == grip)
        generalized = jac[rows].T @ d.efc_force[rows]
        lever = d.geom_xpos[t.handles[i]] - d.xpos[t.board]
        out[i, :3] = generalized[:3]
        out[i, 3:] = d.xmat[t.board].reshape(3, 3) @ generalized[3:] - np.cross(lever, out[i, :3])
    return out


class Trace:
    """Observe the solver immediately after mj_step and the task after mj_forward."""

    def __init__(self, t):
        self.t, self.step, self.evaluate = t, t._servo_step, t._evaluate
        self.names = [t.model.geom(i).name for i in range(t.model.ngeom)]
        self.force = np.zeros(6)
        self.contacts = defaultdict(lambda: defaultdict(lambda: np.zeros(9)))
        self.applied = self.post = (0.0, None, ())
        self.ms = self.phase = self.steps = 0
        self.bin = np.zeros((2, 6))
        self.wrist_error = np.zeros(2)
        self.wrist_peak = np.zeros(2)
        self.packet_peak = np.zeros(2)
        self.packet_error = np.zeros(2)
        self.vertical_peak = np.zeros(2)

    def forces(self, ms, start, stop, peak):
        m, d = self.t.model, self.t.data
        for i, contact in enumerate(d.contact):
            mj.mj_contactForce(m, d, i, self.force)
            f = float(self.force[0])
            if f <= 0:
                continue
            a, b = contact.geom
            pair = tuple(sorted((self.names[a], self.names[b])))
            if f > peak[0]:
                peak = (f, ms + start / 8 if start < 8 else ms, pair)
            kinds = {name.split("_", 1)[0] for name in pair}
            if "marble" in kinds and kinds <= {"guard", "wall", "marble"}:
                self.contacts[pair][ms][start:stop] += f
        return peak

    def advance(self, sample):
        self.step(sample)
        # mj_step still holds the constraints that produced the integration.
        # Index a force by the beginning of the interval on which it acted.
        width = {0.001: 8, 0.000125: 1}[self.t.model.opt.timestep]
        self.applied = self.forces(self.ms, self.phase, self.phase + width, self.applied)
        self.steps += 1
        self.phase += width
        wrench = handle_wrench(self.t)
        self.bin += wrench * (width / 8)
        peaks = np.linalg.norm(wrench.reshape(2, 2, 3), axis=2).max(axis=0)
        self.wrist_peak = np.maximum(self.wrist_peak, peaks)
        self.vertical_peak[0] = max(self.vertical_peak[0], abs(wrench[:, 2]).max())

    def after_forward(self, raised):
        if self.phase != 8:
            raise RuntimeError("Incomplete 1 ms interval")
        self.phase = 0
        self.ms += 1
        self.post = self.forces(self.ms, 8, 9, self.post)
        # One 1 ms mean has the same numerical value as its impulse in mN s.
        actual = self.t.wrenches[self.t.wrench_cursor - 1]
        error = abs(self.bin - actual).reshape(2, 2, 3).max(axis=(0, 2))
        self.wrist_error = np.maximum(self.wrist_error, error)
        self.bin.fill(0)
        self.evaluate(raised)

    def packet(self):
        # Only a complete, nonterminal 50 ms command gets a subsequent policy read.
        t = self.t
        obs = sensor_readings(
            t,
            {
                "proprio": t.proprio(),
                "robot": t.drive.joint_state(t.data),
                "wrist_load_n": t.wrist_loads(),
            },
        )
        self.vertical_peak[1] = max(self.vertical_peak[1], max(map(abs, obs["wrist_load_n"])))
        packet = np.array(t.pad_readings(obs["robot"]["qpos"])["handle_wrenches"])
        peaks = np.linalg.norm(packet.reshape(2, 2, 3), axis=2).max(axis=0)
        self.packet_peak = np.maximum(self.packet_peak, peaks)
        error = abs(packet - t.wrenches.mean(axis=0)).reshape(2, 2, 3).max(axis=(0, 2))
        self.packet_error = np.maximum(self.packet_error, error)

    def summary(self):
        t = self.t
        if (
            self.post[0] != t.peak
            or self.steps != self.ms + 7 * t.impact_window.refined_ms
            or abs(t.data.time * 1000 - self.ms) > 1e-5
            or t.data.warning.number.any()
            or t.reason == "invalid_physics"
        ):
            raise RuntimeError("Unexpected force, clock or physics state")
        events = strikes(self.contacts)
        # The packet covers just the trailing 10 ms of each 50 ms command.
        last_packet = (t.steps - int(t.done)) * 50
        missed = sum(
            at % 50 < 40 or at >= last_packet
            for event in events
            if (at := event["at_ms"]) is not None
        )
        return {
            "solver_steps": self.steps,
            "solver_peak": {
                "n": round(self.applied[0], 7),
                "ms": self.applied[1],
                "pair": self.applied[2],
            },
            "forward_peak": {"n": round(self.post[0], 7), "ms": self.post[1], "pair": self.post[2]},
            "strike_count": sum(e["at_ms"] is not None for e in events),
            "strike_peaks_outside_wrench_windows": missed,
            "strongest_strikes": events[:3],
            "handle": {
                "solver_peak_n_nm": self.wrist_peak.round(7).tolist(),
                "packet_peak_n_nm": self.packet_peak.round(7).tolist(),
                "max_bin_error_mns_mnms": self.wrist_error.tolist(),
                "max_packet_rounding_n_nm": self.packet_error.round(7).tolist(),
                "peak_abs_fz_n": {
                    "solver": round(float(self.vertical_peak[0]), 7),
                    "packet_wrist_load": float(self.vertical_peak[1]),
                },
            },
        }


def replay(meta, row, case, commands=83):
    if case.seed not in (0, 1, 2) or not case.layout.guarded or not case.paired_ball:
        raise ValueError("Use paired development captures for Deflect seeds 0 to 2")
    if commands is not None and commands < 1:
        raise ValueError("Expected a positive command count")
    actions = row["actions"][:commands]
    if (
        not actions
        or row["id"] != case.id
        or not meta.get("refine_impacts")
        or not meta.get("wrist_sensors")
    ):
        raise ValueError("Expected matching impact-window actions")
    with closing(
        FourServoTrial(
            case.layout,
            arm=meta["arm"],
            wrist_sensors=True,
            refine_impacts=True,
            pattern=case.paired_ball,
        )
    ) as t:
        if t.scene_hash != row["scene_sha256"]:
            raise ValueError("Scene mismatch")
        trace = Trace(t)
        with (
            patch.object(t, "_servo_step", trace.advance),
            patch.object(t, "_evaluate", trace.after_forward),
        ):
            for action in actions:
                t.step(action)
                if t.done:
                    break
                trace.packet()
        result = t.result()
        full = len(actions) == len(row["actions"])
        differences = [k for k, v in result.items() if row[k] != v] if full else None
        return {
            "id": case.id,
            "actions_sha256": hashlib.sha256(json.dumps(actions[: t.steps]).encode()).hexdigest(),
            "archive_differences": differences,
            "result": result,
            **trace.summary(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--case", default="fd-0000-A")
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--commands", type=int, default=83)
    limit.add_argument("--full", action="store_true")
    args = parser.parse_args()
    meta, rows, cases = read_run(args.archive)
    if args.commands < 1 or not (args.all or args.case in meta["case_ids"]):
        parser.error("Choose an archived case and a positive command count")
    reports = [
        replay(meta, r, c, None if args.full else args.commands)
        for r, c in zip(rows, cases, strict=True)
        if args.all or c.id == args.case
    ]
    text = json.dumps(reports, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
