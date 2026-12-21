"""Audit published Hurdle motion by independent separating-axis tests.

    python -m tools.audit_hurdle_sweep --out runs/hurdle-sweep.json

The two collision boxes share a constant Y interval. Project them onto X, Z
and the two rotating axes of the bar. No calls to the task's clearance helper.
The sweep certificate covers linear interpolation of carriage X and hinge
angle, not an unknown trajectory between observations on real hardware.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.experiment import run

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/research/trials"
RUNS = ("rail-hurdle-001", "rail-hurdle-astra-001")
EPS_MM = 1e-9


def projections(states, ridge):
    """Return signed separating-axis gaps and the vertical lift to contact in mm."""
    x, angle = states.T
    c, s = np.cos(angle), np.sin(angle)
    dx, dz = x - ridge - 42 * s, 110 - 23 - 42 * c
    horizontal = abs(dx) - 1.5 - 12 * abs(c) - 42 * abs(s)
    vertical = dz - 4 - 12 * abs(s) - 42 * abs(c)
    gap = np.maximum(horizontal, vertical)
    # Raising the obstacle along Z closes each face-normal separation at a
    # rate given by its vertical component. The last axis to close sets lift.
    for offset, z, radius in (
        (dx * c - dz * s, -s, 12 + 1.5 * abs(c) + 4 * abs(s)),
        (dx * s + dz * c, c, 42 + 1.5 * abs(s) + 4 * abs(c)),
    ):
        gap = np.maximum(gap, abs(offset) - radius)
        lift = np.divide(
            offset * np.sign(z) - radius,
            abs(z),
            out=np.full_like(z, -np.inf),
            where=abs(z) > 1e-14,
        )
        vertical = np.maximum(vertical, lift)
    return gap, np.where(horizontal <= 0, vertical, np.inf)


def bounds(states, ridge):
    gap, vertical = projections(states, ridge)
    dx, da = np.abs(np.diff(states, axis=0)).T
    # Every point is within hypot(12,84) of the pivot. Its path length in
    # one step cannot exceed span. Propagate the two endpoint lower bounds
    # on Euclidean distance inward. A positive mean certifies the interval.
    span = dx + np.hypot(12, 84) * da
    lower = (gap[:-1] + gap[1:] - span) / 2
    return gap, vertical, span, lower


def sweep(states, ridge, dt_us):
    """Refine uncertain intervals. An unresolved interval never receives a pass."""
    gap, vertical, span, lower = bounds(states, ridge)
    hidden = unresolved = 0
    suspect = np.flatnonzero((lower <= EPS_MM) & (gap[:-1] > 0) & (gap[1:] > 0))
    for k in suspect:
        fine, _, _, sub = bounds(np.linspace(states[k], states[k + 1], 257), ridge)
        if fine.min() <= 0:
            hidden += 1
        elif sub.min() <= EPS_MM:
            unresolved += 1
        lower[k] = sub.min()
    hits = np.flatnonzero(gap <= 0)
    lead = None
    if len(hits) and hits[0] > 0:
        # The solver detects contact at the beginning of a step. Locate the
        # preceding geometric entry inside the final separated-to-overlap step.
        a, b = states[hits[0] - 1 : hits[0] + 1]
        lo, hi = 0.0, 1.0
        for _ in range(30):
            u = (lo + hi) / 2
            if projections(np.array([a + u * (b - a)]), ridge)[0][0] > 0:
                lo = u
            else:
                hi = u
        lead = round(dt_us * (1 - hi), 5)
    separated = not len(hits) and not hidden and not unresolved
    dense = None
    if separated and np.isfinite(vertical.min()):
        # Only intervals whose lower bound permits a smaller gap are relevant.
        i = np.flatnonzero(lower <= vertical.min() + 1e-10)
        refined = np.linspace(states[i], states[i + 1], 257).reshape(-1, 2)
        dense = round(float(projections(refined, ridge)[1].min()), 6)
    return {
        "certified_separated": separated,
        "distance_lower_bound_mm": float(np.floor(lower.min() * 1e6) / 1e6) if separated else None,
        "dense_min_vertical_mm": dense,
        "max_corner_travel_bound_mm": float(np.ceil(span.max() * 1e6) / 1e6),
        "first_overlap_state": int(hits[0]) if len(hits) else None,
        "estimated_entry_before_overlap_us": lead,
        "refined_intervals": len(suspect),
        "hidden_overlaps": hidden,
        "unresolved_intervals": unresolved,
    }


def traversed(states, ridge):
    """Require the entire rectangle first to the left, then to the right."""
    x, angle = states.T
    center = x - 42 * np.sin(angle) - ridge
    radius = 12 * abs(np.cos(angle)) + 42 * abs(np.sin(angle)) + 1.5
    left = np.flatnonzero(center < -radius)
    return bool(len(left) and np.any((center > radius)[left[0] + 1 :]))


def geometry(t):
    m, d = t.model, t.data
    bar, ridge = m.geom("bar").id, m.geom("hurdle").id
    ids = [bar, ridge]
    if not (
        np.all(m.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX)
        and np.allclose(m.geom_size[ids] * 1000, [[12, 8, 42], [1.5, 8, 4]])
        and np.allclose(d.geom_xpos[bar] * 1000, [0, 34, 68])
        and np.allclose(d.geom_xpos[ridge, 1:] * 1000, [34, 23])
        and np.allclose(d.geom_xmat[ids], np.eye(3).reshape(-1))
        and np.allclose(d.xanchor[m.joint("swing").id] * 1000, [0, 34, 110])
        and np.allclose(d.xaxis[:2], [[1, 0, 0], [0, 1, 0]])
        and not np.any(m.geom_margin[ids])
    ):
        raise ValueError("The collision boxes no longer match the audit geometry")
    return float(d.geom_xpos[ridge, 0]) * 1000


def contact_power(d, contact, force, before):
    """Project one solved force onto entering and exiting relative velocities.

    The elliptic solver exposes normal, two sliding and optional angular rows.
    Keep the contact frame and force fixed. Only generalized velocity changes.
    """
    rows = slice(contact.efc_address, contact.efc_address + contact.dim)
    jac = d.efc_J.reshape(-1, d.qvel.size)[rows]
    velocity = jac @ np.column_stack((before, d.qvel))
    load = force[: contact.dim]
    if not (
        np.allclose(load, d.efc_force[rows], atol=1e-10)
        and np.allclose(velocity[:, 0], d.efc_vel[rows], atol=1e-10)
    ):
        raise ValueError("Incompatible contact basis or pre-step velocity")
    work_rate = load[:, None] * velocity
    return np.stack((work_rate[0], work_rate[1:3].sum(axis=0), work_rate[3:].sum(axis=0)))


class Trace:
    def __init__(self):
        self.states = [(0.0, 0.0)]
        self.ready = None
        self.terminal = None

    def __call__(self, t):
        if len(self.states) == 1:
            self.ridge = geometry(t)
        m, d = t.model, t.data
        if self.ready is None and t.on_step.route_clear:
            self.ready = len(self.states)
        self.states.append((1000 * d.qpos[0], d.qpos[1]))
        if not t.error:
            self.before = d.qvel.copy()
            return
        if mj.mj_isSparse(m) or m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC:
            raise ValueError("Expected the dense elliptic contact solver")
        force = np.zeros(6)
        groups = {"hand": [], "ridge": []}
        power = {key: np.zeros((3, 2)) for key in groups}
        for i, contact in enumerate(d.contact):
            names = [m.geom(g).name for g in contact.geom]
            mj.mj_contactForce(m, d, i, force)
            if set(names) == {"hurdle", "bar"}:
                key = "ridge"
            elif 16 in m.geom_contype[contact.geom]:
                key = "hand"
            else:
                raise ValueError(f"Unclassified contact {names}")
            if force[0] > 0:
                power[key] += contact_power(d, contact, force, self.before)
                groups[key].append(
                    {
                        "pair": names,
                        "normal_n": float(force[0]),
                        "depth_um": round(-1e6 * contact.dist, 5),
                    }
                )
        self.terminal = {}
        for key, points in groups.items():
            total = sum(p["normal_n"] for p in points)
            components = ("normal", "sliding", "angular", "total")
            watts = np.vstack((power[key], power[key].sum(axis=0))).round(6)
            for p in points:
                p["normal_n"] = round(p["normal_n"], 6)
            self.terminal[key] = {
                "points": points,
                "normal_n": round(total, 6),
                "step_mns": round(1000 * t.dt * total, 6),
                "power_entering_w": dict(zip(components, watts[:, 0].tolist(), strict=True)),
                "power_exiting_w": dict(zip(components, watts[:, 1].tolist(), strict=True)),
            }
        if abs(self.terminal["hand"]["normal_n"] - t.force) > 1e-5:
            raise ValueError("Contact classification disagrees with the hand load")


def replay(row, dt):
    trace = Trace()
    result = run(
        "reversing-rail",
        row["seed"],
        3,
        dt=dt,
        interface="servo",
        rgb=True,
        model="audit",
        actions=[step["action"] for step in row["trajectory"]],
        joint_profile=row.get("joint_profile"),
        on_step=trace,
    )
    if (
        result["scene"] != row["scene"]
        or result["physics"]["warnings"]
        or result["physics"]["external"]
    ):
        raise ValueError("Scene or physics mismatch")
    if dt == 0.002:
        for field in ("trajectory", "reason", "physics", "journey"):
            if result[field] != row[field]:
                raise ValueError(f"Archived {field} changed")
    states = np.asarray(trace.states)
    us = 1000 * result["integration_ms"]
    report = sweep(states, trace.ridge, us)
    hit = result["reason"] == "hurdle_contact"
    passed = trace.ready is not None and traversed(states[trace.ready :], trace.ridge)
    # mj_step's contact array belongs to the pre-integration state. The task
    # exits before sampling the state following a terminal obstacle impact.
    sampled = states[:-1] if hit else states
    vertical = projections(sampled, trace.ridge)[1].min()
    official = result["journey"]["min_gap_mm"]
    if (None if np.isinf(vertical) else round(float(vertical), 5)) != official:
        raise ValueError("Independent vertical projection disagrees with the recorded gap")
    return {
        "step_us": us,
        "reason": result["reason"],
        "crossed": result["journey"]["hurdle_crossed"],
        "clean_pass_after_index": passed and report["certified_separated"],
        "sampled_vertical_mm": official,
        "peak_hand_n": result["physics"]["peak_hand_force_n"],
        "terminal_step": trace.terminal,
        "ridge_contact_state": len(states) - 2 if hit else None,
        **report,
    }


def audit(folder):
    cases = []
    for name in RUNS:
        for seed in (128, 129):
            raw = (folder / name / f"reversing-rail-{seed:04}" / "episode.json").read_bytes()
            row = json.loads(raw)
            if (row["task"], row["level"], row["seed"]) != ("reversing-rail", 3, seed):
                raise ValueError("Expected the two level 3 Hurdle captures")
            cases.append(
                {
                    "run": name,
                    "seed": seed,
                    "episode_sha256": sha256(raw).hexdigest(),
                    "replays": [replay(row, dt) for dt in (0.002, 0.001)],
                }
            )
    return {
        "scope": (
            "MuJoCo simulation diagnostic only. Frozen actions replayed from reset. "
            "Positive distance bounds certify separation under linear interpolation of X and angle. "
            "Dense vertical gaps are numerical estimates. An early stop can be separated without crossing. "
            "Terminal normal forces sum active points. Impulses cover only the terminating solver step. "
            "Power uses the same solved force and pre-step Jacobian at both entering and exiting "
            "velocities. Positive values add energy to that component of relative motion."
        ),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.trials), indent=2, allow_nan=False) + "\n")
