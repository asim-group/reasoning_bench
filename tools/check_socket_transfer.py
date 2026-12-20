"""Swap paired geometry or dynamics while replaying fixed joint trajectories."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.catch_transfer import settings, variable
from lab.cli import _logs
from lab.experiment import dump, run
from lab.keyhole_track import enclosed
from lab.moving_catch import chute_index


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


class PortTrace:
    """Measure the first lid contact before the simulator ends an episode."""

    def __init__(self, seed):
        self.strike = None
        self.port = settings(seed)[2] if variable(seed) else 74

    def __call__(self, trial):
        # A simultaneous jaw overload takes priority over the task error.
        if trial.error not in ("chute_contact", "overload") or self.strike is not None:
            return
        m, d = trial.model, trial.data
        lid = m.body("chute").id
        foot = d.body("latch")
        rotation = foot.xmat.reshape(3, 3)
        delta = 1000 * foot.xpos[:2] - [self.port, -65]
        clearance = 18 - abs(delta) - abs(rotation[:2]) @ [16, 16, 8]
        loads = {}
        wrench = np.zeros(6)
        for i, contact in enumerate(d.contact):
            ids = m.geom_bodyid[contact.geom]
            if lid not in ids:
                continue
            other = m.body(int(ids.sum() - lid)).name
            mj.mj_contactForce(m, d, i, wrench)
            loads[other] = loads.get(other, 0.0) + float(wrench[0])
        if not loads:
            return
        self.strike = {
            "command": trial.used,
            "foot_center_offset_mm": delta.round(5).tolist(),
            "port_clearance_xy_mm": clearance.round(6).tolist(),
            "foot_tilt_deg": round(float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1)))), 4),
            "cup_x_mm": round(float(d.body("carriage").xpos[0] * 1000), 4),
            "normal_load_n": {k: round(v, 5) for k, v in loads.items()},
        }


def replay(row, dest, dt):
    trace = ContactTrace() if row["task"] == "offset-socket" else None
    if row["task"] == "moving-catch" and chute_index(dest) is not None:
        trace = PortTrace(dest)
    result = run(
        row["task"],
        dest,
        row["level"],
        model="replay",
        interface=row["interface"],
        actions=[s["action"] for s in row["trajectory"]],
        start_grasped=bool(row.get("setup_steps")),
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
        if trace is not None:
            payload["lid_contact"] = trace.strike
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
        if row.get("setup_steps") != twin.get("setup_steps"):
            raise ValueError("Cannot swap trials with different pickup conditions")
        if row.get("sensor_profile") != twin.get("sensor_profile"):
            raise ValueError("Cannot swap trials with different sensor resolutions")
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
            if row["task"] == "keyhole-track" and enclosed(i):
                if not row["camera_only"] or len(first) != 1 or first != other:
                    raise ValueError("Expected matched oblique views of the enclosure")
            elif row["task"] == "keyhole-track":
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
