"""Measure sustained Bayonet loads from archived joint actions at a chosen step."""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.experiment import run


class WrenchTrace:
    """Track forces on the plug, accounting for the opposing pin lever arms."""

    def __init__(self):
        self.steps = []
        self.wrench = np.empty(6)
        self.groups = ("pad_left", "pad_right", "gate", "ledge", "cover", "seat", "other")

    def initialize(self, m):
        self.plug = m.geom_bodyid == m.body("plug").id
        self.group = []
        for i in range(m.ngeom):
            name = m.geom(i).name
            if name.startswith(("pocket", "deep")):
                self.group.append(5)
            else:
                self.group.append(
                    next((k for k, s in enumerate(self.groups[:5]) if name.startswith(s)), 6)
                )

    def __call__(self, t):
        m, d = t.model, t.data
        if not self.steps:
            self.initialize(m)
        step = np.zeros((len(self.groups), 4))
        for j in range(d.ncon):
            c = d.contact[j]
            a, b = c.geom
            if self.plug[b]:
                sign = 1
            elif self.plug[a]:
                sign, a = -1, b
            else:
                continue
            group = self.group[a]
            if group == 5 and sign * c.frame[2] > -0.99999:
                group = 6
            mj.mj_contactForce(m, d, j, self.wrench)
            # Contact wrench acts on geom[1]. Rotate force and moment to world coordinates.
            force, moment = self.wrench.reshape(2, 3) @ c.frame.reshape(3, 3)
            x, y = c.pos[0], c.pos[1] - 0.150
            tau = sign * (x * force[1] - y * force[0] + moment[2])
            step[group, 0] += self.wrench[0]
            step[group, 1] += np.sqrt(force @ force)
            step[group, 2] += sign * force[2]
            step[group, 3] += tau
        self.steps.append(step)

    def report(self, dt):
        data = np.asarray(self.steps)
        groups = dict(zip(self.groups, data.transpose(1, 0, 2), strict=True))
        groups["handle"] = data[:, :2].sum(axis=1)
        groups["guide"] = data[:, 2:5].sum(axis=1)

        def peak(x, ms=20):
            count = round(ms / 1000 / dt)
            total = np.cumsum(np.r_[0.0, x])
            return round(float(np.max(abs(total[count:] - total[:-count])) / count), 6)

        return {
            k: {
                "normal_20ms_n": peak(g[:, 0]),
                "sum_magnitudes_20ms_n": peak(g[:, 1]),
                "axial_20ms_n": peak(g[:, 2]),
                "yaw_20ms_nm": peak(g[:, 3]),
                "axial_5ms_n": peak(g[:, 2], 5),
                "sum_magnitudes_impulse_ns": round(float(g[:, 1].sum() * dt), 6),
            }
            for k, g in groups.items()
        }


def measure(seed, actions, step_ms, *, joint_profile=None):
    trace = WrenchTrace()
    result = run(
        "bayonet",
        seed,
        3,
        interface="servo",
        actions=actions,
        dt=step_ms * 8 / 1000,
        on_step=trace,
        joint_profile=joint_profile,
    )
    if result["integration_ms"] != step_ms:
        raise ValueError("Unexpected Bayonet integration step")
    physics = result["physics"]
    if physics["external"] or physics["warnings"]:
        raise ValueError(f"Invalid physics for seed {seed}")
    return {
        "seed": seed,
        "step_ms": step_ms,
        "reason": result["reason"],
        "hold_ms": result["lock"]["longest_hold_ms"],
        "peak_penetration_mm": physics["penetration_mm"],
        "loads": trace.report(step_ms / 1000),
    }


def program(archive, seed):
    if archive.is_file():
        calibration = json.loads(archive.read_bytes())
        case = next(row for row in calibration["cases"] if row["seed"] == seed)
        return (
            calibration["prefix"]
            + calibration["guides"][case["mode"]]
            + calibration["releases"][str(case["upward_n"])],
            calibration.get("joint_profile"),
        )
    ep = json.loads((archive / f"bayonet-{seed:04}" / "episode.json").read_bytes())
    if (ep["task"], ep["level"], ep["seed"], ep["interface"]) != ("bayonet", 3, seed, "servo"):
        raise ValueError(f"Unexpected episode for seed {seed}")
    return [e["action"] for e in ep["trajectory"]], ep.get("joint_profile")


def compact(row):
    loads = row["loads"]
    fields = ("seed", "step_ms", "reason", "hold_ms", "peak_penetration_mm")
    out = {k: row[k] for k in fields}
    for k in ("pad_left", "pad_right", "handle"):
        out[k + "_normal_n"] = round(loads[k]["normal_20ms_n"], 3)
    for k in ("handle", "gate", "ledge", "cover", "guide", "seat"):
        out[k + "_axial_n"] = round(loads[k]["axial_20ms_n"], 3)
        if k != "seat":
            out[k + "_yaw_nm"] = round(loads[k]["yaw_20ms_nm"], 4)
    out["seat_5ms_n"] = round(loads["seat"]["axial_5ms_n"], 3)
    out["guide_sum_n"] = round(loads["guide"]["sum_magnitudes_20ms_n"], 3)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Episode directory or press-selection.json")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--step-ms", type=float, choices=(0.25, 0.125), default=0.25)
    parser.add_argument("--out", type=Path, required=True, help="Compact CSV or detailed JSON")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    rows = []
    for seed in args.seeds:
        actions, profile = program(args.archive, seed)
        rows.append(measure(seed, actions, args.step_ms, joint_profile=profile))
    if args.out.suffix == ".csv":
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=compact(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(map(compact, rows))
    else:
        args.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
