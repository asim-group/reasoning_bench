"""Swap paired geometry or dynamics while replaying fixed joint trajectories."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.cli import _logs
from lab.experiment import dump, run


class ContactTrace:
    """An offline observer. The policy never receives a pin pose or contact identity."""

    def __init__(self):
        self.pin = None
        self.first = None
        self.peak = 0.0
        self.force = np.zeros(6)

    def __call__(self, trial):
        d, m = trial.data, trial.model
        if self.pin is None:
            (self.pin,) = np.flatnonzero(m.geom_matid == m.material("socket_pin").id)
            self.socket = m.body("socket").id
            self.plate = m.body("plate").id
        if self.first is not None and not d.ncon:
            return
        a, b = d.contact.geom.T
        ai, bi = m.geom_bodyid[a], m.geom_bodyid[b]
        ids = np.flatnonzero(
            ((ai == self.plate) & (bi == self.socket)) | ((ai == self.socket) & (bi == self.plate))
        )
        load = 0.0
        for i in ids:
            mj.mj_contactForce(m, d, i, self.force)
            if self.force[0] <= 0.0:
                continue
            hit = self.pin in d.contact[i].geom
            if hit:
                load += float(self.force[0])
            if self.first is None:
                self.first = {
                    "command": trial.used,
                    "part": "pin" if hit else "plate",
                    "offset_xy_mm": ((d.geom_xpos[self.pin, :2] - d.xpos[self.socket, :2]) * 1000)
                    .round(3)
                    .tolist(),
                }
        self.peak = max(load, self.peak)


def replay(row, dest, dt):
    trace = ContactTrace() if row["task"] == "offset-socket" else None
    result = run(
        row["task"],
        dest,
        row["level"],
        model="replay",
        interface=row["interface"],
        actions=[s["action"] for s in row["trajectory"]],
        rgb=False,
        dt=dt,
        replay_integration_ms=row["integration_ms"] * dt * 1000 / row["step_ms"],
        on_step=trace,
    )
    if dest == row["seed"] and dt == 0.002:
        for field in (
            "success",
            "scene",
            "initial",
            "prompt",
            "trajectory",
            "physics",
            "support_loads",
            *(("rail_trace",) if row["task"] == "inertial-trim" else ()),
            *(("passage",) if row["task"] == "keyhole-track" else ()),
            *(("ride",) if row["task"] == "moving-catch" else ()),
        ):
            if row[field] != result[field]:
                raise ValueError(f"Nominal replay differs in {field}")
    p = result["physics"]
    if row["task"] == "moving-catch":
        payload = {"ride": result["ride"]}
    elif row["task"] == "keyhole-track":
        payload = {"passage": result["passage"]}
    elif row["task"] == "inertial-trim":
        from lab.inertial_trim import result as load_result

        payload = {
            "bearing": load_result(result),
            "rail": {k: v for k, v in result["rail_trace"].items() if k != "after_command_mm"},
        }
    else:
        payload = {"first_contact": trace.first, "peak_pin_normal_n": round(trace.peak, 4)}
    return {
        "destination": dest,
        "integration_ms": result["integration_ms"],
        "success": result["success"],
        "replay_outcome": result["reason"],
        **payload,
        "peak_hand_n": p["peak_hand_force_n"],
        "penetration_mm": p["penetration_mm"],
        "warnings": p["warnings"],
        "external": p["external"],
    }


def compare(folder):
    rows = {r["seed"]: r for r in _logs(folder).values()}
    if not rows or any(i ^ 1 not in rows for i in rows):
        raise ValueError("Supply both members of each pair")
    report = []
    for i, row in sorted(rows.items()):
        twin = rows[i ^ 1]
        if row["task"] not in (
            "offset-socket",
            "inertial-trim",
            "keyhole-track",
            "moving-catch",
        ) or any(
            row[k] != twin[k]
            for k in (
                "task",
                "level",
                "interface",
                "initial",
                "prompt",
                "model",
                "camera_only",
                "max_calls",
                "renderer",
                "rgb",
                "step_ms",
                "integration_ms",
            )
        ):
            raise ValueError("Unmatched task, hardware or actor settings")
        if row["rgb"]:
            first = row["calls"][0].get("image_sha256")
            other = twin["calls"][0].get("image_sha256")
            if not first or not other:
                raise ValueError("Missing initial camera evidence")
            if row["task"] == "keyhole-track":
                if len(first) != 3 or len(other) != 3 or first[2] == other[2]:
                    raise ValueError("Expected distinct front views of the gates")
            elif first != other:
                raise ValueError("Different initial camera evidence")
        report.append(
            {
                "source": i,
                "outcome": row["reason"],
                "replays": [replay(row, dest, dt) for dest in (i, i ^ 1) for dt in (0.002, 0.001)],
            }
        )
    return {
        "scope": "Offline fixed-command replay. A stopped policy can exhaust its recorded actions.",
        "matched_both_steps": sum(all(r["success"] for r in t["replays"][:2]) for t in report),
        "swapped_both_steps": sum(all(r["success"] for r in t["replays"][2:]) for t in report),
        "trials": report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    data = compare(args.folder)
    dump(args.out, data)
    print(
        data["matched_both_steps"], "matched,", data["swapped_both_steps"], "swapped at both steps"
    )
