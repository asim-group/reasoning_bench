"""Reproduce the Marble Maze gravity and rolling checks without a controller."""

from math import atan2, cos, degrees, sin

import mujoco as mj
import numpy as np
from marble_maze.bimanual import scene
from marble_maze.layout import cases

_ROLL_S = 0.300
_SETTLE_S = 0.050
_ANGLES = (0.04, 0.084, 0.14)


def _sample(model, duration, *, angle=0.0, drop=False):
    """Set up the stand and ball once, then let MuJoCo integrate both free bodies."""
    data = mj.MjData(model)
    tray = data.joint("tray")
    ball = data.joint("marble")
    board = data.body("carriage")
    rotation = board.xmat.reshape(3, 3)
    # The weld expresses the world frame relative to the tray, hence the inverse.
    tray.qpos[3:] = [cos(angle / 2), 0, sin(angle / 2), 0]
    model.equality("stand").data[6:10] = tray.qpos[3:] * [1, -1, -1, -1]
    mj.mj_forward(model, data)
    start = ball.qpos[:3].copy()
    ball.qpos[:3] = rotation @ start
    if drop:
        ball.qpos[2] += 0.060
    initial_z = ball.qpos[2]
    deck = {i for i in range(model.ngeom) if model.geom(i).name.startswith("deck_")}
    dt = model.opt.timestep
    times = np.arange(round(duration / dt) + 1) * dt
    positions = np.zeros((len(times), 3))
    tilt_error = 0.0
    for i, t in enumerate(times[1:], 1):
        mj.mj_step(model, data)
        mj.mj_forward(model, data)
        if drop and data.ncon:
            raise RuntimeError("The free-fall sample reached the tray")
        if any(deck.isdisjoint(contact.geom) for contact in data.contact):
            raise RuntimeError("The ball struck a wall during calibration")
        if not drop and t >= _SETTLE_S and not data.ncon:
            raise RuntimeError("The ball left the deck during calibration")
        # Measure the fall in world coordinates and travel relative to the deck.
        if drop:
            positions[i, 2] = initial_z - ball.qpos[2]
        else:
            positions[i] = rotation.T @ (ball.qpos[:3] - board.xpos) - start
            tilt_error = max(tilt_error, abs(atan2(rotation[0, 2], rotation[0, 0]) - angle))

    if not drop and not angle:
        return {"max_drift_mm": float(np.linalg.norm(positions[:, :2], axis=1).max() * 1000)}

    # Fit x(t) = x0 + v0*t + a*t²/2. Ignore the first 50 ms of deck contact.
    first = 0 if drop else round(_SETTLE_S / dt)
    distance = positions[:, 2 if drop else 0]
    measured = float(2 * np.polyfit(times[first:], distance[first:], 2)[0])
    travel = float(distance[-1] * 1000)
    if drop:
        return {"measured_m_s2": measured, "drop_mm": travel}

    velocity = np.empty(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, model.body("ball").id, velocity, 0)
    return {
        "measured_m_s2": measured,
        "travel_mm": travel,
        "speed_m_s": float(rotation[:, 0] @ velocity[3:]),
        "spin_rad_s": float(rotation[:, 1] @ velocity[:3]),
        "max_tilt_error_rad": tilt_error,
    }


def run_check() -> dict:
    """Measure one smoke scene at its native timestep and again at half that step."""
    case = cases("smoke")[0]
    _, model = scene(case.layout, None)
    dt = model.opt.timestep
    gravity = float(-model.opt.gravity[2])
    radius = float(model.geom("marble").size[0])
    mass = float(model.body("ball").mass[0])
    inertia = model.body("ball").inertia
    fall = _sample(model, 0.1, drop=True)
    level = _sample(model, 1.0)
    inclines = []
    for angle in _ANGLES:
        row = _sample(model, _ROLL_S, angle=angle)
        ideal = 5 / 7 * gravity * sin(angle)
        row.update(
            angle_rad=angle, ideal_m_s2=ideal, error_pct=100 * (row["measured_m_s2"] / ideal - 1)
        )
        inclines.append(row)

    model.opt.timestep = dt / 2
    fine = _sample(model, 0.1, drop=True)
    fall.update(
        duration_s=0.1, half_step_m_s2=fine["measured_m_s2"], half_step_drop_mm=fine["drop_mm"]
    )
    level.update(duration_s=1.0, half_step_max_drift_mm=_sample(model, 1.0)["max_drift_mm"])
    for row in inclines:
        fine = _sample(model, _ROLL_S, angle=row["angle_rad"])
        row["half_step_m_s2"] = fine["measured_m_s2"]
        row["half_step_travel_mm"] = fine["travel_mm"]

    passed = (
        abs(gravity - 9.81) < 1e-6
        and np.allclose(inertia, 0.4 * mass * radius**2, atol=1e-14)
        and abs(fall["measured_m_s2"] - gravity) < 0.001
        and abs(fall["half_step_m_s2"] - gravity) < 0.001
        and max(level["max_drift_mm"], level["half_step_max_drift_mm"]) < 0.01
        and all(
            abs(r["error_pct"]) < 3
            and abs(r["measured_m_s2"] - r["half_step_m_s2"]) < 0.001
            and abs(r["travel_mm"] - r["half_step_travel_mm"]) < 0.1
            and abs(r["spin_rad_s"] * radius - r["speed_m_s"]) < 0.001
            and r["max_tilt_error_rad"] < 1e-5
            for r in inclines
        )
    )
    return {
        "case_id": case.id,
        "mujoco": mj.__version__,
        "gravity_m_s2": gravity,
        "mass_kg": mass,
        "radius_m": radius,
        "principal_inertia_kg_m2": inertia.tolist(),
        "timestep_s": dt,
        "free_fall": fall,
        "level": level,
        "fit_window_s": [_SETTLE_S, _ROLL_S],
        "inclines": inclines,
        "passed": passed,
    }


def format_check(report: dict) -> str:
    """Summarize the controlled measurements in units visible on the tray."""
    dt = report["timestep_s"] * 1000
    ms = report["fit_window_s"][1] * 1000
    lines = [
        f"Marble Maze   {report['case_id']}   MuJoCo {report['mujoco']}   {dt:g} ms step",
        f"Free fall   {report['free_fall']['measured_m_s2']:.5f} m/s²",
        f"Level drift {report['level']['max_drift_mm']:.5f} mm in 1 s",
        "",
        f"Tilt      Ideal m/s²   Measured m/s²    Error   Travel in {ms:g} ms",
    ]
    for row in report["inclines"]:
        lines.append(
            f"{degrees(row['angle_rad']):5.2f}°    {row['ideal_m_s2']:10.4f}"
            f"   {row['measured_m_s2']:13.4f}   {row['error_pct']:+5.2f}%"
            f"   {row['travel_mm']:7.2f} mm"
        )
    delta = max(abs(r["travel_mm"] - r["half_step_travel_mm"]) for r in report["inclines"])
    lines.extend(
        [
            "",
            f"Maximum change in travel at {dt / 2:g} ms   {delta:.4f} mm",
            "PASS" if report["passed"] else "FAIL",
            "This checks simulated motion at fixed slopes. Hardware calibration is separate.",
        ]
    )
    return "\n".join(lines)
