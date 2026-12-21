"""Reintegrate a recorded flywheel launch and compare it with a passive bearing."""

import argparse
import json
from math import degrees
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.experiment import run
from lab.flywheel import fixture


class Bearing:
    """Compare solver torque with the lever arm and moment of each contact."""

    def __init__(self):
        self.wrench = np.empty(6)
        self.samples = []
        self.max_error = self.impulse = 0.0

    def initialize(self, t):
        m, d = t.model, t.data
        self.first_tick = t.ticks
        jid = m.joint("spin").id
        self.v = int(m.jnt_dofadr[jid])
        self.q = int(m.jnt_qposadr[jid])
        self.rotor = m.geom_bodyid == m.jnt_bodyid[jid]
        self.center = d.xanchor[jid, :2].copy()
        column = np.empty(m.nv)
        unit = np.zeros(m.nv)
        unit[self.v] = 1
        mj.mj_mulM(m, d, column, unit)
        self.inertia = column[self.v]
        self.drag = m.dof_damping[self.v]
        self.dt = t.dt
        if not (
            self.inertia > 0
            and self.drag > 0
            and np.allclose(column, self.inertia * unit)
            and np.allclose(d.xaxis[jid], [0, 0, 1])
            and m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
            and not any((m.jnt_limited[jid], m.jnt_stiffness[jid], m.dof_frictionloss[self.v]))
        ):
            raise ValueError("The free-bearing model does not apply")

    def __call__(self, t):
        if not self.samples:
            self.initialize(t)
        d = t.data
        moment = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom
            if not (self.rotor[a] or self.rotor[b]):
                continue
            mj.mj_contactForce(t.model, d, i, self.wrench)
            force, torque = self.wrench.reshape(2, 3) @ c.frame.reshape(3, 3)
            x, y = c.pos[:2] - self.center
            moment += (1 if self.rotor[b] else -1) * (x * force[1] - y * force[0] + torque[2])
        self.impulse += self.dt * moment
        load = d.qfrc_constraint[self.v]
        self.max_error = max(self.max_error, abs(load - moment))
        self.samples.append((d.qpos[self.q], d.qvel[self.v], load))

    def result(self, row):
        release = row["coast"]["release"]
        result = {
            "integration_ms": row["integration_ms"],
            "outcome": row["reason"],
            "peak_torque_error_nm": float(self.max_error),
            "contact_impulse_nms": float(self.impulse),
            "free": None,
        }
        if not release or row["reason"] == "recontact":
            return result
        # The release tick records the post-step state of the last loaded contact.
        start = release["last_contact_tick"] - self.first_tick
        q, w, torque = np.asarray(self.samples[start:]).T
        if len(q) < 2 or abs(degrees(q[0]) - release["turn_deg"]) > 1e-6:
            raise ValueError("Release sample does not match the recorded last contact")
        tau = self.inertia / self.drag
        steps = np.arange(len(q))
        continuous = w[0] * np.exp(-steps * self.dt / tau)
        discrete = w[0] * np.exp(-steps * np.log1p(self.dt / tau))

        def error(speed):
            return degrees(np.max(abs(q - (q[0] + tau * (w[0] - speed)))))

        rest = degrees(q[0] + tau * w[0])
        result["free"] = {
            "rest_deg": rest,
            "rest_error_deg": rest - fixture(row["seed"])[0],
            "impulse_error_deg": abs(rest - degrees(self.impulse / self.drag)),
            "peak_continuous_error_deg": error(continuous),
            "peak_discrete_error_deg": error(discrete),
            "peak_constraint_nm": float(np.max(abs(torque[1:]))),
            "peak_energy_rise_j": float(max(0, np.max(np.diff(0.5 * self.inertia * w * w)))),
        }
        return result


def audit(row):
    if row["task"] != "flywheel" or row["interface"] != "servo":
        raise ValueError("Expected a Flywheel servo episode")
    if row["step_ms"] != 2:
        raise ValueError("The half-step comparison needs a 2 ms controller recording")
    actions = [step["action"] for step in row["trajectory"]]
    results = []
    for factor in (1, 2):
        trace = Bearing()
        measured = run(
            "flywheel",
            row["seed"],
            row["level"],
            interface="servo",
            joint_profile=row.get("joint_profile"),
            actions=actions,
            dt=row["step_ms"] / (1000 * factor),
            on_step=trace,
        )
        if factor == 1:
            for field in ("scene", "trajectory", "final", "coast", "physics"):
                if measured[field] != row[field]:
                    raise ValueError(f"Nominal replay differs for {field}")
        results.append(trace.result(measured))
    return {"seed": row["seed"], "steps": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.folder.glob("flywheel-*/episode.json"))
    if not files:
        parser.error("No Flywheel episodes found")
    report = {
        "scope": "Frozen motor commands at the recorded and half time step. No policy reruns.",
        "cases": [audit(json.loads(path.read_bytes())) for path in files],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
