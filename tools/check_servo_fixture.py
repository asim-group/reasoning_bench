"""Audit the two SO-101 handle couplings without a policy, renderer or IK.

Run `python -m tools.check_servo_fixture --out runs/servo/fixture.json --raw runs/servo/trace.npz`.
The same 20 Hz actions and 1 kHz setpoint ramp drive both physics resolutions.
'stopped' means the command script ended. These probes are not maze scores.
The jaw meshes are fixed visuals. Their radial clearance measures home alignment
only, and cannot establish the coefficient of friction or the holding torque.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.bimanual import SIDES, TwoArms
from marble_maze.layout import pair
from marble_maze.servo import ServoTrial

from reasoning_bench.robots import select_robot

COLUMNS = [
    "time_s",
    "height_m",
    "left_n",
    "left_z_n",
    "left_nm",
    "right_n",
    "right_z_n",
    "right_nm",
]


def edge_clearance(model, data, geom, handle):
    """Minimum signed radial gap of mesh edges within the handle cylinder's length."""
    mesh = model.geom_dataid[geom]
    start = model.mesh_vertadr[mesh]
    points = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
    world = data.geom_xpos[geom] + points @ data.geom_xmat[geom].reshape(3, 3).T
    local = (world - data.geom_xpos[handle]) @ data.geom_xmat[handle].reshape(3, 3)
    radius, half = model.geom_size[handle, :2]
    first = model.mesh_faceadr[mesh]
    faces = model.mesh_face[first : first + model.mesh_facenum[mesh]]
    a = local[faces.ravel()]
    b = local[np.roll(faces, 1, axis=1).ravel()]
    # Clip each edge to the finite axial span, then minimize radius along it.
    keep = (np.minimum(a[:, 2], b[:, 2]) <= half) & (np.maximum(a[:, 2], b[:, 2]) >= -half)
    a, b = a[keep], b[keep]
    diff = b - a
    dz = diff[:, 2]
    lo = np.divide(-half - a[:, 2], dz, out=np.zeros_like(dz), where=dz != 0)
    hi = np.divide(half - a[:, 2], dz, out=np.ones_like(dz), where=dz != 0)
    a, diff = a[:, :2], diff[:, :2]
    fraction = -(a * diff).sum(axis=1) / np.maximum((diff * diff).sum(axis=1), 1e-30)
    fraction = np.clip(
        fraction, np.maximum(0, np.minimum(lo, hi)), np.minimum(1, np.maximum(lo, hi))
    )
    return np.linalg.norm(a + fraction[:, None] * diff, axis=1).min(initial=np.inf) - radius


def calibration(trial):
    """Use the imported manufacturer's mesh vertices in the actual reset pose."""
    m, d = trial.model, trial.data
    gaps = {}
    for side, handle in zip(SIDES, trial.handles, strict=True):
        for label, link in (("fixed", "gripper_link"), ("moving", "moving_jaw_so101_v1_link")):
            body = m.body(f"{side}_{link}").id
            meshes = np.flatnonzero(
                (m.geom_bodyid == body) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)
            )
            gap = min(edge_clearance(m, d, g, handle) for g in meshes)
            gaps[f"{side}_{label}"] = round(float(gap) * 1000, 8)
    return gaps


class Probe(ServoTrial):
    """Read each weld's wrench at the actual handle, before mj_forward replaces it."""

    def _integrate(self):
        m, d = self.model, self.data
        for _ in range(self.parts):
            super()._integrate()
            sample = [d.time, d.qpos[2]]
            for i, grip in enumerate(self.grips):
                if not self.closed[i]:
                    sample.extend([0.0] * 3)
                    continue
                rows = (d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == grip)
                if rows.sum() != 6:
                    raise RuntimeError("Missing handle constraint")
                # Map just this weld to the tray free joint. Its angular part is
                # expressed in the tray frame and measured about the tray origin.
                load = np.zeros(d.nefc)
                load[rows] = d.efc_force[rows]
                qforce = np.empty(m.nv)
                mj.mj_mulJacTVec(m, d, qforce, load)
                arm = d.geom_xpos[self.handles[i]] - d.xpos[self.board]
                torque = d.xmat[self.board].reshape(3, 3) @ qforce[3:6] - np.cross(arm, qforce[:3])
                sample.extend([np.linalg.norm(qforce[:3]), qforce[2], np.linalg.norm(torque)])
            self.samples.append(sample)


def scripts(home):
    """Fixed joint deltas in URDF order. One ramp tick is 50 ms."""
    hold = [1, 1] + [0.0] * 10
    top = np.array([0.0, 0.3395, 0.102, 1.1268, 1.61947])
    lift = [1, 1] + ((top - home) / 14).tolist() * 2
    pickup = [hold] + [lift] * 14 + [hold] * 8
    yield "pickup", pickup
    for name, left, right in (
        ("roll", [0, 0, 0, -0.03, 0], [0, 0, 0, -0.03, 0]),
        ("pitch", [0, 0.03, 0, -0.03, 0], [0, -0.03, 0, 0.03, 0]),
        ("opposed_pan", [0.02, 0, 0, 0, 0], [-0.02, 0, 0, 0, 0]),
        ("wrist_twist", [0, 0, 0, 0, 0.03], [0, 0, 0, 0, 0.03]),
        ("fast_roll", [0, 0, 0, 0.045, 0], [0, 0, 0, 0.045, 0]),
    ):
        yield name, pickup + [[1, 1] + left + right] + [hold] * 4
    wait = [[0.0] * 12] * 6
    yield "delayed_pair", wait + [hold] * 2
    yield "delayed_single", wait + [[0, 1] + [0.0] * 10, hold]


def audit():
    _, arm = select_robot("so101", task="marble-maze")
    layout = pair(0, maze="runoff")[0]
    report = {"case": "mr-0000-A", "ball": "solid", "columns": COLUMNS, "runs": {}}
    raw = {}
    for name, actions in scripts(arm["home"]):
        raw[name + "_commands"] = np.asarray(actions)
        for parts in (1, 2):
            key = f"{name}_{1000 // parts}us"
            with closing(Probe(layout, arm=arm)) as t:
                if "reset_edge_clearance_mm" not in report:
                    report["reset_edge_clearance_mm"] = calibration(t)
                    report["asset_sha256"] = arm["asset_sha256"]
                    report["grip_solref"] = t.model.eq_solref[t.grips].tolist()
                t.parts, t.samples = parts, []
                t.model.opt.timestep /= parts
                for action in actions:
                    t.step(action)
                    if t.done:
                        break
                d = t.data
                trace = raw[key] = np.asarray(t.samples)
                if (
                    t.reason == "invalid_physics"
                    or d.warning.number.any()
                    or d.qfrc_applied.any()
                    or d.xfrc_applied.any()
                    or not np.isfinite(trace).all()
                ):
                    raise RuntimeError(f"Invalid dynamics in {key}")
                force = trace[:, [2, 5]]
                moment = trace[:, [4, 7]]
                if not np.allclose(
                    [force.max(), moment.max()], [t.max_load, t.max_moment], atol=1e-10, rtol=0
                ):
                    raise RuntimeError(f"Independent wrench and grading disagree in {key}")
                row, hand = np.unravel_index(force.argmax(), force.shape)
                report["runs"][key] = {
                    "outcome": t.result()["reason"],
                    "time_ms": round(d.time * 1000),
                    "height_mm": round(float(d.qpos[2]) * 1000, 4),
                    "peak_force_n": round(float(force.max()), 5),
                    "vertical_at_peak_n": round(float(trace[row, 3 + hand * 3]), 5),
                    "peak_moment_nm": round(float(moment.max()), 5),
                    "peak_effort_nm": round(t.max_effort, 5),
                    "peak_pad_error_mm": round(t.max_gap * 1000, 5),
                }
    return report, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="Optional .npz of commands and substep traces")
    args = parser.parse_args()
    with (
        patch.object(TwoArms, "command", side_effect=AssertionError("Unexpected IK")),
        patch.object(TwoArms, "loaded_command", side_effect=AssertionError("Unexpected IK")),
    ):
        report, raw = audit()
    if args.raw:
        args.raw.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.raw, **raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
