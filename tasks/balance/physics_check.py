"""Audit the passive Balance deck from rest with known static loads, without an arm."""

from math import atan2, degrees

import mujoco as mj
import numpy as np

from . import scene
from .layout import Layout

# Right-hand weight in grams and its lever arm in millimetres. Zero leaves the
# loose weights on the table. The captive 100 g reference stays at -240 mm.
CASES = ((0, 0), (100, 216), (100, 240), (100, 250), (200, 120), (300, 80), (400, 250))
DURATION_S = 6
ANGLE_TOL_DEG = 0.1
TORQUE_TOL_NM = 1e-6


def _prediction(model, mass, distance):
    """Gravity torque and static angle for a load that stays on its mark."""
    # The beam and centred trim have zero first moment at the hinge. Use the
    # yoke's compiled mass centroid because its plates are irregular meshes.
    yoke = model.body("yoke")
    yoke_drop = -float(yoke.mass[0] * (yoke.pos[2] + yoke.ipos[2]))
    horizontal = mass * distance - 0.100 * 0.240
    below = 0.450 * 0.060 + yoke_drop - (mass + 0.100) * 0.0335
    # At angle a, torque is g * (horizontal * cos(a) - below * sin(a)).
    free = degrees(atan2(horizontal, below))
    return 9.81 * horizontal, free, max(-18.0, min(18.0, free))


def _simulate(model, mass, distance, dt):
    model.opt.timestep = dt
    data = mj.MjData(model)
    if mass:
        # Initialize the free box on the horizontal mat. Only contacts support
        # it from here on. No external force or motion command is supplied.
        data.joint("free0").qpos[:3] = np.array(scene.PIVOT) + [
            distance,
            0,
            scene.MAT_TOP + scene.HALF,
        ]
    mj.mj_forward(model, data)
    axis = model.joint("pivot").dofadr[0]
    pivot = data.joint("pivot")
    # At rest the bias contains gravity alone. The free cube has separate
    # coordinates, so include its weight moment about the hinge exactly once.
    gravity_torque = -data.qfrc_bias[axis]
    if mass:
        vertical = model.joint("free0").dofadr[0] + 2
        lever = data.body("cube0").xipos[0] - data.joint("pivot").xanchor[0]
        gravity_torque += lever * data.qfrc_bias[vertical]

    angles = np.empty(round(DURATION_S / dt))
    external = 0.0
    applied_wrench = False
    for i in range(len(angles)):
        mj.mj_step(model, data)
        angles[i] = degrees(pivot.qpos[0])
        external = max(external, abs(data.qfrc_applied[axis]), abs(data.qfrc_actuator[axis]))
        applied_wrench |= bool(data.xfrc_applied.any())
    if not np.isfinite(angles).all():
        raise ValueError("Non-finite beam angle. Check the pivot and contact solver.")

    # Use the final half second to distinguish rest from a turning point.
    tail = angles[-round(0.5 / dt) :]
    return {
        "step_ms": dt * 1000,
        "gravity_torque_nm": round(float(gravity_torque), 8),
        "angle_120ms_deg": round(float(angles[round(0.120 / dt) - 1]), 6),
        "settled_deg": round(float(tail.mean()), 6),
        "settled_span_deg": round(float(np.ptp(tail)), 6),
        "peak_abs_deg": round(float(np.max(abs(angles))), 6),
        "peak_external_pivot_torque_nm": float(external),
        "external_body_wrench": applied_wrench,
        "warnings": sum(w.number for w in data.warning),
    }


def _case(grams, mm):
    mass, distance = grams / 1000, mm / 1000
    layout = Layout(2, (mass or 0.100, 0.200, 0.300))
    model = mj.MjModel.from_xml_string(scene.xml(layout))
    torque, free, predicted = _prediction(model, mass, distance)
    dt = model.opt.timestep
    runs = [_simulate(model, mass, distance, step) for step in (dt, dt / 2)]
    failures = []
    if not np.allclose(model.opt.gravity, [0, 0, -9.81], atol=1e-8, rtol=0):
        failures.append("Check gravity and its direction")
    if model.joint("pivot").limited[0]:
        failures.append("Check for a software limit replacing the physical stops")
    for run in runs:
        issues = []
        if run["warnings"]:
            issues.append("MuJoCo warnings")
        if run["peak_external_pivot_torque_nm"] or run["external_body_wrench"]:
            issues.append("external forcing")
        if abs(run["gravity_torque_nm"] - torque) > TORQUE_TOL_NM:
            issues.append("initial gravity moment")
        if abs(torque) > TORQUE_TOL_NM and run["angle_120ms_deg"] * torque <= 0:
            issues.append("swing direction")
        if abs(run["settled_deg"] - predicted) > ANGLE_TOL_DEG:
            issues.append("static equilibrium")
        if run["settled_span_deg"] > ANGLE_TOL_DEG:
            issues.append("settling")
        if run["peak_abs_deg"] > 19:
            issues.append("stop compression")
        if issues:
            failures.append(f"Check {', '.join(issues)} at {run['step_ms']:g} ms")
    if abs(runs[0]["settled_deg"] - runs[1]["settled_deg"]) > ANGLE_TOL_DEG:
        failures.append("Check timestep convergence")
    return {
        "right_g": grams,
        "right_mm": mm,
        "predicted_torque_nm": round(torque, 8),
        "unconstrained_deg": round(free, 6),
        "predicted_deg": round(predicted, 6),
        "runs": runs,
        "failures": failures,
    }


def check():
    rows = [_case(*case) for case in CASES]
    return {
        "mujoco": mj.__version__,
        "reference_g": 100,
        "reference_mm": -240,
        "duration_s": DURATION_S,
        "angle_tolerance_deg": ANGLE_TOL_DEG,
        "torque_tolerance_nm": TORQUE_TOL_NM,
        "cases": rows,
        "passed": all(not row["failures"] for row in rows),
    }


def show(report):
    print("Balance   |   100 g at −240 mm   |   positive angles mean right side down")
    normal, fine = report["cases"][0]["runs"]
    print("Right load       Torque (N·m)           Angle (degrees)")
    print(
        "                 expected  MuJoCo       120 ms   static   "
        f"{normal['step_ms']:g} ms step   {fine['step_ms']:g} ms step"
    )
    for row in report["cases"]:
        a, b = row["runs"]
        label = (
            f"{row['right_g']} g at {row['right_mm']} mm" if row["right_g"] else "Reference only"
        )
        print(
            f"{label:16} {row['predicted_torque_nm']:+.6f} {a['gravity_torque_nm']:+.6f}"
            f"    {a['angle_120ms_deg']:+7.3f} {row['predicted_deg']:+8.3f}"
            f" {a['settled_deg']:+9.3f} {b['settled_deg']:+11.3f}"
            f"   {'FAIL' if row['failures'] else 'PASS'}"
        )
        for issue in row["failures"]:
            print("  " + issue)
    print(
        f"Static angles include ±18° stops. Settled readings average the last 0.5 s of {DURATION_S} s."
    )
    runs = [run for row in report["cases"] for run in row["runs"]]
    torque = max(run["peak_external_pivot_torque_nm"] for run in runs)
    print(
        f"Peak external pivot torque {torque:g} N·m   |   "
        f"MuJoCo warnings {sum(run['warnings'] for run in runs)}"
    )
    print(
        "This checks the simulated rig alone. Hardware calibration and arm handling are separate."
    )
