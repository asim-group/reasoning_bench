"""Passive Reversing Rail diagnostics on development seeds 32–39.

    python -m tools.audit_rail_slot --out runs/continuous/rail-mechanics-0416.json

Give the free driver an initial velocity once, from centre or the opposite
flank. No hand contact, target tracking, extra forces or policy evaluation.
Read the actual unilateral tendon limit. Its force can vanish while the
compliant mechanism is still beyond the nominal slot boundary.
"""

import argparse
import json
from contextlib import closing
from copy import copy
from dataclasses import dataclass, replace
from math import cos, log1p, sin
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.core import Trial
from lab.reversing_rail import Journey, build, layout

from tools.check_pendulum import pivot

SEEDS = range(32, 40)
SUBSTEPS = (4, 8, 16, 32)
SPEED = 0.240
STRESS = (0.85, 1.15, 1.70)


@dataclass(frozen=True)
class Rig:
    ratio: float
    play: float
    driver: float
    cart: float
    moment: float
    coupling: float
    gravity: float
    damping: np.ndarray

    @property
    def effective(self):
        # Eliminate the free hinge at vertical from the 2 by 2 inertia block.
        return self.cart - self.coupling**2 / self.moment

    def energy(self, angle, velocity):
        x, omega, u = velocity
        return (
            (self.cart * x**2 + self.moment * omega**2 + self.driver * u**2) / 2
            + self.coupling * cos(angle) * x * omega
            + self.gravity * (1 - cos(angle))
        )

    def prediction(self, reverse):
        # du/dt = -k*u so du/dx = -k before the first loaded flank.
        distance = self.play * (2 if reverse else 1) / abs(self.ratio)
        k = self.damping[2] / self.driver
        free = -log1p(-k * distance / SPEED) / k
        incoming = (SPEED - k * distance) * (-1 if reverse else 1)
        # Instantaneous inelastic match. Compliance and rail drag act during
        # the real collision, so this is a comparison scale, not a target.
        matched = (
            self.ratio * incoming * self.driver / (self.driver + self.ratio**2 * self.effective)
        )
        return free, incoming, matched

    def corrected(self, angle, sign, impulse):
        """Recover common velocity from momentum and measured external impulses.

        P_drive + ratio * P_cart cancels internal pin load. The pendulum
        angular momentum includes the moving pivot's contribution.
        """
        h = self.coupling * cos(angle)
        p = self.driver * SPEED * sign + impulse[2] + self.ratio * impulse[0]
        mass = self.cart - h**2 / self.moment
        return (
            self.ratio
            * (p - self.ratio * h * impulse[1] / self.moment)
            / (self.driver + self.ratio**2 * mass)
        )


def inspect(t, seed):
    m, d = t.model, t.data
    _, ratio, _ = layout(seed)
    spec = pivot(m, d)
    rig = Rig(
        ratio,
        float(m.tendon_range[0, 1]),
        float(m.body_subtreemass[m.body("driver").id]),
        float(m.body_subtreemass[m.body("cart").id]),
        spec["pivot_kg_m2"],
        spec["coupling_kg_m"],
        spec["gravity_nm"],
        m.dof_damping[:3].copy(),
    )
    matrix = np.empty((m.nv, m.nv))
    mj.mj_fullM(m, d, matrix)
    expected = [[rig.cart, rig.coupling, 0], [rig.coupling, rig.moment, 0], [0, 0, rig.driver]]
    if not (
        m.ntendon == 1
        and m.tendon("drive_slot").id == 0
        and m.tendon_limited[0]
        and m.neq == 1
        and m.equality("finger_mimic").id == 0
        and np.allclose(m.tendon_range[0], [-0.004, 0.004])
        and np.array_equal(m.wrap_objid, [0, 2])
        and np.allclose(m.wrap_prm, [1, -ratio])
        and np.allclose(matrix[:3, :3], expected, atol=1e-12, rtol=1e-10)
        and np.allclose([rig.cart, rig.driver, spec["mass_kg"]], [0.35, 0.12, 0.09])
        and np.allclose(m.dof_frictionloss[:3], [0.38, 0, 0])
        and np.allclose(rig.damping, [0.65, 0.00009, 0.15])
        and not np.any(d.qpos[:3])
        and not np.any(d.qvel[:3])
    ):
        raise ValueError("Unexpected slot, transmission, mass matrix or initial state")
    return rig


def launch(t, rig, reverse):
    """Integrate until the first flank clears, including the force-free return."""
    d, dt, r = t.data, t.dt, rig.ratio
    q, v = d.qpos[:3], d.qvel[:3]
    if reverse:
        q[2] = rig.play / abs(r)
    sign = -1 if reverse else 1
    v[2] = sign * SPEED
    initial = rig.energy(q[1], v)
    peak_energy, pre_energy = initial, None
    work = defect = impulse = force_peak = 0.0
    start = end = matched = None
    correction = np.zeros(3)
    journey = Journey(t, 3, None)
    t.on_step = journey
    for i in range(round(0.10 / dt)):
        before, angle = v.copy(), q[1]
        t._step()
        if t.external or t.error or d.ncon or d.qfrc_actuator[:3].any():
            raise ValueError(f"Unexpected force, contact or invalid physics: {t.error}")
        # A geom contact is not involved. Use the actual signed tendon Jacobian
        # for work and the dry-friction row for external horizontal momentum.
        limit = d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_TENDON
        dry = d.efc_type == mj.mjtConstraint.mjCNSTR_FRICTION_DOF
        jac = d.efc_J.reshape(-1, t.model.nv)[:, :3]
        load = jac[limit].T @ d.efc_force[limit]
        drag = jac[dry].T @ d.efc_force[dry] - rig.damping * v
        # Account for the moving pivot and gravity in the hinge's momentum.
        change = drag * dt
        change[1] -= sin(angle) * (rig.gravity + rig.coupling * before[0] * before[1]) * dt
        correction += change
        work += (load + drag) @ ((before + v) / 2) * dt
        energy = rig.energy(q[1], v)
        peak_energy = max(peak_energy, energy)
        defect = max(defect, abs(energy - initial - work))
        force = abs(load[0])
        if force > 0:
            impulse += dt * force
            force_peak = max(force_peak, force)
            if start is None:
                start, arriving = i * dt, before[2]
                pre_energy = rig.energy(angle, before)
            # At maximum compression both sliders have matched speeds after
            # applying the signed ratio. Interpolate the zero of relative speed.
            a, b = r * before[2] - before[0], r * v[2] - v[0]
            if matched is None and a * b <= 0 and a != b:
                u = a / (a - b)
                matched = before[0] + (v[0] - before[0]) * u
                corrected = rig.corrected(
                    angle + (q[1] - angle) * u, sign, correction - (1 - u) * change
                )
        elif start is None:
            if np.any(v[:2]) or np.any(q[:2]):
                raise ValueError("Output moved while driver was free")
        elif end is None:
            end = i * dt
            unloaded = rig.energy(angle, before)
        if start is not None and abs(q[0] - r * q[2]) < rig.play:
            break
    if end is None or matched is None or abs(q[0] - r * q[2]) >= rig.play:
        raise ValueError("Incomplete collision or no separation")
    # Integrate momentum of both bodies separately. The slot multiplies the
    # force at the input by -ratio. Rail drag and dry friction are external.
    pin = np.copysign(impulse, sign * r)
    cart_p = rig.cart * v[0] + rig.coupling * cos(q[1]) * v[1]
    drive_dp = rig.driver * (v[2] - sign * SPEED)
    momentum_error = max(abs(cart_p - correction[0] - pin), abs(drive_dp - correction[2] + r * pin))
    return {
        "first_load_ms": 1000 * start,
        "incoming_mm_s": 1000 * arriving,
        "matched_cart_mm_s": 1000 * matched,
        "momentum_match_mm_s": 1000 * corrected,
        "loaded_ms": 1000 * (end - start),
        "clear_ms_after_hit": 1000 * ((i + 1) * dt - start),
        "peak_force_n": force_peak,
        "impulse_mns": 1000 * impulse,
        "compression_mm": 1000 * journey.deflection,
        "before_mj": 1000 * pre_energy,
        "unloaded_mj": 1000 * unloaded,
        "max_gain_mj": 1000 * (peak_energy - initial),
        "max_work_error_uj": 1e6 * defect,
        "momentum_error_uns": 1e6 * momentum_error,
    }


def branch(trial):
    """Keep the original settled state and episode counters for every launch."""
    t = copy(trial)
    t.data = copy(trial.data)
    return t


def limits(trial, rig):
    """Stop at the first rejection, preserving its actual measured excursion."""
    results = []
    excursion = []
    for speed in STRESS:
        t = branch(trial)
        t.on_step = Journey(t, 3, None)
        t.data.qvel[2] = speed
        t._settle(0.02)
        results.append(t.error or "no_trip")
        excursion.append(round(float(1000 * t.on_step.deflection), 6))
    for side in (-1, 1):
        t = branch(trial)
        d = t.data
        t.on_step = Journey(t, 3, None)
        # 1 mm clearance at the furthest carriage. The slot is centred.
        d.qpos[2] = side * 0.167 / max(1, abs(rig.ratio))
        d.qpos[0] = rig.ratio * d.qpos[2]
        d.qvel[:3] = [side * rig.ratio * 0.15, 0, side * 0.15]
        t._settle(0.02)
        results.append(t.error or "no_trip")
    return results, excursion


def audit(seed, substeps=SUBSTEPS):
    if seed not in SEEDS:
        raise ValueError("Development seeds 32 to 39 only")
    traces = [[], []]
    stops = []
    for n in substeps:
        with closing(Trial(replace(build(seed, 3), substeps=n))) as trial:
            rig = inspect(trial, seed)
            for reverse in (False, True):
                traces[reverse].append(launch(branch(trial), rig, reverse))
            stops.append(limits(trial, rig))
    result = {"seed": seed, "ratio": rig.ratio, "effective_g": round(1000 * rig.effective, 6)}
    for reverse, key in enumerate(("centre", "reversal")):
        free, incoming, match = rig.prediction(reverse)
        result[key] = {
            "free_ms": round(float(1000 * free), 6),
            "free_end_mm_s": round(float(1000 * incoming), 6),
            "inelastic_mm_s": round(float(1000 * match), 6),
            **{k: [round(float(row[k]), 7) for row in traces[reverse]] for k in traces[reverse][0]},
        }
    result["limit_results"] = [s for s, _ in stops]
    result["stress_excursion_mm"] = [x for _, x in stops]
    return result


def report():
    cases = [audit(seed) for seed in SEEDS]
    traces = [c[k] for c in cases for k in ("centre", "reversal")]
    changes = {}
    for metric in ("matched_cart_mm_s", "impulse_mns", "peak_force_n", "compression_mm"):
        delta = max(abs(row[metric][0] / row[metric][-1] - 1) for row in traces)
        changes[metric] = round(100 * delta, 4)
    return {
        "scope": (
            "Unscored launches from rest of the output. Centre and reversal start the driver "
            "at +240 and -240 mm/s with 4 and 8 mm free output travel. Arrays follow "
            "integration_ms. Energy covers both sliders and the pendulum. Inelastic match "
            "assumes instantaneous engagement. Momentum match uses measured external impulses. "
            "Stress speeds are diagnostic, including two selected after a sweep. Excursions "
            "stop at first rejection or 20 ms. No physical hardware was measured."
        ),
        "integration_ms": [2 / n for n in SUBSTEPS],
        "mass_g": {"driver": 120, "cart": 260, "pendulum": 90},
        "limits": [f"{speed} m/s" for speed in STRESS] + ["drive left", "drive right"],
        "max_change_pct_vs_finest": changes,
        "stress_flips": {
            f"{speed} m/s": [
                c["seed"] for c in cases if len({s[i] for s in c["limit_results"]}) > 1
            ]
            for i, speed in enumerate(STRESS)
        },
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(report(), allow_nan=False, separators=(",", ":")) + "\n")
