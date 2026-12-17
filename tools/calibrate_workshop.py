"""Check the standalone two-pan balance against mechanics and optional measurements.

CSV columns are left_g, right_g and angle_deg. Enter the masses added to each
empty pan and the settled beam angle in degrees, positive when the right side is
lower. The simulation assumes centred loads rigidly attached to the pans.
"""

import argparse
import csv
import json
from hashlib import sha256
from math import atan2, degrees, isfinite, pi, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

ASSET = Path(__file__).resolve().parents[1] / "tasks/balance/assets/workshop.xml"
SIDES = ("left", "right")
LOAD_STEPS_G = (-5, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 5)


def _loaded_model(source, left_g, right_g):
    # Recompile so the distributed inertia, pan mass and centre of mass all change.
    root = ET.fromstring(source)
    for side, grams in zip(SIDES, (left_g, right_g), strict=True):
        root.find(f".//geom[@name='load_{side}']").set("mass", str(grams / 1000))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _moments(model):
    # At rest each free pan transmits its weight at its pin, regardless of how
    # far below the pin the contents hang. Only the yoke turns with the beam.
    beam = model.body("yoke")
    moment = beam.mass[0] * beam.ipos
    for side in SIDES:
        pan = model.body("pan_" + side)
        moment += pan.mass[0] * pan.pos
    return moment[0], -moment[2]


def _static(source, left_g, right_g):
    model = _loaded_model(source, left_g, right_g)
    unconstrained = atan2(*_moments(model))
    predicted = float(np.clip(unconstrained, *model.joint("fulcrum").range))
    data = mj.MjData(model)
    pivot = data.joint("fulcrum")
    # Use successive windows so a turning point cannot pass as equilibrium.
    for _ in range(30):
        before = pivot.qpos[0]
        mj.mj_step(model, data, nstep=round(5 / model.opt.timestep))
        if abs(pivot.qpos[0] - before) < 1e-6 and np.max(np.abs(data.qvel)) < 1e-5:
            break
    else:
        raise ValueError(f"Unsettled after 150 s with loads {left_g:g} g and {right_g:g} g")
    angle = degrees(pivot.qpos[0])
    return {
        "left_g": left_g,
        "right_g": right_g,
        "at_stop": predicted != unconstrained,
        "predicted_deg": round(degrees(predicted), 7),
        "simulated_deg": round(angle, 7),
        "error_deg": round(angle - degrees(predicted), 7),
    }


def _impulse(model):
    """Compare a free ring-down with a linear model whose pans stay vertical."""
    beam = model.body("yoke")
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, beam.iquat)
    # Rotate principal inertias onto the hinge axis and apply the parallel-axis
    # theorem. The pans translate with their pins in the small-angle limit.
    inertia = np.dot(beam.inertia, rotation.reshape(3, 3)[1] ** 2)
    inertia += beam.mass[0] * np.dot(beam.ipos[::2], beam.ipos[::2])
    for side in SIDES:
        pan = model.body("pan_" + side)
        inertia += pan.mass[0] * np.dot(pan.pos[::2], pan.pos[::2])
    stiffness = -model.opt.gravity[2] * _moments(model)[1]
    decay = sum(model.dof_damping) / (2 * inertia)
    frequency = sqrt(stiffness / inertia - decay**2)
    data = mj.MjData(model)
    pivot = data.joint("fulcrum")
    impulse = 0.0004
    axis = model.joint("fulcrum").dofadr[0]
    dt = model.opt.timestep
    data.qfrc_applied[axis] = impulse / dt
    mj.mj_step(model, data)
    data.qfrc_applied[axis] = 0
    speed = float(pivot.qvel[0])
    stride = round(0.01 / dt)
    times = np.arange(1, 801) * stride * dt
    simulated = np.empty_like(times)
    for index in range(len(times)):
        mj.mj_step(model, data, nstep=stride - int(index == 0))
        simulated[index] = degrees(pivot.qpos[0])
    predicted = np.degrees(
        impulse / (inertia * frequency) * np.exp(-decay * times) * np.sin(frequency * times)
    )
    # Interpolate two downward zero crossings to avoid rounding to whole samples.
    i = np.flatnonzero((simulated[:-1] > 0) & (simulated[1:] <= 0))
    crossings = times[i] + stride * dt * simulated[i] / (simulated[i] - simulated[i + 1])
    return {
        "impulse_nm_s": impulse,
        "sample_interval_s": stride * dt,
        "duration_s": float(times[-1]),
        "predicted_initial_rad_s": impulse / inertia,
        "simulated_initial_rad_s": speed,
        "predicted_period_s": 2 * pi / frequency,
        "simulated_period_s": float(crossings[1] - crossings[0]) if len(i) >= 2 else None,
        "predicted_peak_deg": float(predicted.max()),
        "simulated_peak_deg": float(simulated.max()),
        "max_abs_error_deg": float(np.max(np.abs(simulated - predicted))),
        "final_deg": float(simulated[-1]),
    }


def _compare(source, path):
    columns = ["left_g", "right_g", "angle_deg"]
    rows, cache = [], {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(columns):
            raise ValueError(f"Expected CSV columns {', '.join(columns)}")
        for record in reader:
            try:
                left, right, angle = (float(record[key]) for key in columns)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid number on CSV line {reader.line_num}") from exc
            if (
                None in record
                or not all(map(isfinite, (left, right, angle)))
                or min(left, right) < 0
            ):
                raise ValueError(f"Invalid measurement on CSV line {reader.line_num}")
            if (left, right) not in cache:
                cache[left, right] = _static(source, left, right)["simulated_deg"]
            simulated = cache[left, right]
            rows.append(
                {
                    "left_g": left,
                    "right_g": right,
                    "measured_deg": angle,
                    "simulated_deg": simulated,
                    "sim_minus_measured_deg": simulated - angle,
                }
            )
    if not rows:
        raise ValueError("CSV contains no measurements")
    errors = np.array([row["sim_minus_measured_deg"] for row in rows])
    return {
        "rows": rows,
        "bias_deg": float(errors.mean()),
        "mae_deg": float(np.abs(errors).mean()),
        "rmse_deg": float(np.sqrt(np.mean(errors**2))),
    }


def check(measurements=None):
    source = ASSET.read_bytes()
    model = mj.MjModel.from_xml_string(source.decode())
    static = [_static(source, 50 + max(-g, 0), 50 + max(g, 0)) for g in LOAD_STEPS_G]
    impulse = _impulse(model)
    error = max(abs(row["error_deg"]) for row in static)
    return {
        "asset_sha256": sha256(source).hexdigest(),
        "mujoco": mj.__version__,
        "timestep_s": model.opt.timestep,
        "gravity_m_s2": -model.opt.gravity[2],
        "static": static,
        "max_static_error_deg": error,
        "impulse": impulse,
        "numerical_checks_passed": error < 0.01 and impulse["max_abs_error_deg"] < 0.01,
        "hardware_comparison": _compare(source, measurements) if measurements is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, help="CSV of measured static angles")
    args = parser.parse_args()
    try:
        report = check(args.measurements)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["numerical_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
