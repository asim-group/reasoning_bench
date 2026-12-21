"""Audit free fall, rolling across a slab seam, and entry into four real sockets.

    python -m tools.check_four_rolling --out runs/four-rolling.json

The test clamps the native tray and moves the starting points of its four
free marbles. All three treatments use the same material and solver. The
solid reference fills the sockets and replaces all flat slabs by one box.
The union treatment keeps the original tray and filters only internal edges.
There are no robot commands, scoring changes or in-flight state corrections.
"""

import argparse
import json
from math import cos, hypot, sin
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from four_marbles.deck import UnionDeck
from four_marbles.layout import SEAT_RADIUS, SPEED_LIMIT, pair
from four_marbles.scene import EDGE, HALF_WIDTH, xml
from marble_maze.scene import RADIUS

STEPS = (1, 0.5, 0.25)
SEAM = 0.075


def fixture(layout, treatment, dt_ms, angle=0):
    """Clamp the tray. Keep gravity in world coordinates and tilt the tray about Y."""
    if treatment not in ("solid", "split", "union") or dt_ms not in STEPS:
        raise ValueError("Unknown surface or time step")
    root = ET.fromstring(xml(layout))
    tray = root.find("worldbody/body[@name='carriage']")
    tray.remove(tray.find("freejoint"))
    tray.set("axisangle", f"0 1 0 {angle}")
    if treatment == "solid":
        for geom in tray.findall("geom"):
            name = geom.get("name", "")
            if name == "deck_0":
                geom.set("size", f"{EDGE} {EDGE} .004")
            elif name.startswith(("deck_", "socket_")):
                tray.remove(geom)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.opt.timestep = dt_ms / 1000
    return m, mj.MjData(m), UnionDeck(m) if treatment == "union" else None


def _validate(d):
    if (
        d.warning.number.any()
        or d.xfrc_applied.any()
        or d.qfrc_applied.any()
        or not np.isfinite(d.qpos).all()
        or not np.isfinite(d.qvel).all()
    ):
        raise ValueError("Invalid dynamics or external force")


def free_fall(dt_ms):
    """Vertical accelerations of four separated spheres in a 30 ms contact-free fall."""
    m, d, _ = fixture(pair(0)[0], "split", dt_ms)
    d.qpos[2::7] = 0.030
    mj.mj_step(m, d, nstep=round(30 / dt_ms))
    _validate(d)
    if d.ncon or (d.qpos[2::7] < RADIUS).any():
        raise ValueError("Unexpected contact in free fall")
    return (d.qvel[2::6] / d.time).round(8).tolist()


def slope(treatment, dt_ms, angle, duration_ms):
    """Four parallel lanes start 1.5 mm before the +75 mm seam, from rest."""
    m, d, surface = fixture(pair(0)[0], treatment, dt_ms, angle)
    tangent = np.array([cos(angle), 0, -sin(angle)])
    normal = np.array([sin(angle), 0, cos(angle)])
    points = d.qpos.reshape(4, 7)[:, :3]
    points[:] = (SEAM - 0.0015) * tangent + RADIUS * normal
    points[:, 1] = [-0.06, -0.02, 0.02, 0.06]
    local = points.copy()
    count = round(duration_ms / dt_ms)
    positions = np.empty((count, 4))
    dual_steps = 0
    for i in range(count):
        if surface is not None:
            local[:, 0] = points @ tangent
            local[:, 2] = points @ normal
            surface.select(local)
        mj.mj_step(m, d)
        positions[i] = points @ tangent
        # The four lanes are clear of all obstacles, rims and each other.
        dual_steps += d.ncon > 4
    _validate(d)
    speeds = d.qvel.reshape(4, 6)[:, :3] @ tangent
    if np.ptp(positions, axis=1).max() > 1e-8 or np.ptp(speeds) > 1e-8:
        raise ValueError("Separated lanes disagree")
    crossed = np.flatnonzero(positions[:, 0] >= SEAM)
    return {
        "cross_ms": (int(crossed[0]) + 1) * dt_ms if crossed.size else None,
        "extra_contact_ms": dual_steps * dt_ms,
        "x_from_seam_mm": round(float(1000 * (positions[-1, 0] - SEAM)), 5),
        "speed_mm_s": round(float(1000 * speeds[0]), 5),
    }


def pockets(layout, treatment, dt_ms, duration_ms=4000):
    """Launch each ball toward its own corner with a 20 mm/s pure roll on level ground."""
    if treatment == "solid":
        raise ValueError("The solid reference has no sockets")
    m, d, surface = fixture(layout, treatment, dt_ms)
    target = np.asarray(layout.pockets)
    sign = np.sign(target[:, 0])
    points = d.qpos.reshape(4, 7)[:, :3]
    v = d.qvel.reshape(4, 6)
    points[:, 0] = sign * 0.071
    points[:, 1] = target[:, 1]
    if surface:
        surface.select(points)
    mj.mj_step(m, d, nstep=round(50 / dt_ms))
    v[:, 0] = sign * 0.020
    v[:, 4] = v[:, 0] / RADIUS
    path = np.empty((round(duration_ms / dt_ms), 4, 3))
    speeds = np.empty((*path.shape[:2], 2))
    for pos, velocity in zip(path, speeds, strict=True):
        if surface:
            surface.select(points)
        mj.mj_step(m, d)
        pos[:] = points
        velocity[:] = v[:, :2]
    _validate(d)
    radial = np.linalg.norm(path[:, :, :2] - target, axis=2)
    below = path[:, :, 2] < RADIUS - 0.0003
    still = (radial <= SEAT_RADIUS) & below & (np.linalg.norm(speeds, axis=2) < SPEED_LIMIT)
    outside = np.flatnonzero(~still.all(axis=1))
    height = RADIUS * hypot(1, layout.depth / HALF_WIDTH) - layout.depth
    return {
        "first_0.3mm_drop_ms": [
            (int(column.argmax()) + 1) * dt_ms if column.any() else None for column in below.T
        ],
        "final_simultaneous_still_ms": duration_ms - (int(outside[-1]) + 1) * dt_ms
        if outside.size
        else duration_ms,
        "final_max_radial_mm": round(float(1000 * radial[-1].max()), 5),
        "final_max_height_error_um": round(float(1e6 * abs(points[:, 2] - height).max()), 4),
    }


def audit():
    m, _, _ = fixture(pair(0)[0], "split", 1)
    slab = m.geom("deck_11")
    if abs(slab.pos[0] - slab.size[0] - SEAM) > 1e-10 or m.geom("deck_0").size[0] != SEAM:
        raise ValueError("Selected seam changed")
    slopes = []
    seats = []
    for dt in STEPS:
        for angle, duration in ((0.001, 1000), (0.020, 200)):
            slopes.append(
                {
                    "dt_ms": dt,
                    "angle_rad": angle,
                    "duration_ms": duration,
                    "ideal_speed_mm_s": round(
                        5 / 7 * abs(m.opt.gravity[2]) * sin(angle) * duration, 5
                    ),
                    **{
                        name: slope(name, dt, angle, duration)
                        for name in ("solid", "split", "union")
                    },
                }
            )
        for seed, variant in ((0, 0), (1, 1)):
            layout = pair(seed)[variant]
            seats.append(
                {
                    "dt_ms": dt,
                    "layout": f"fm-{seed:04d}-{'AB'[variant]}",
                    "depth_mm": round(1000 * layout.depth, 6),
                    **{name: pockets(layout, name, dt) for name in ("split", "union")},
                }
            )
    return {
        "scope": "Fixed tray, four free marbles. No robot, benchmark scores or real-world calibration.",
        "mujoco": mj.__version__,
        "gravity_m_s2": m.opt.gravity.tolist(),
        "ball_mass_kg": float(m.body("ball_0").mass[0]),
        "ball_radius_m": RADIUS,
        "deck_friction": slab.friction.tolist(),
        "socket_friction": m.geom("socket_0_0_1").friction.tolist(),
        "fall": [{"dt_ms": dt, "az_m_s2": free_fall(dt)} for dt in STEPS],
        "slope_protocol": "From rest 1.5 mm before deck_0 to deck_11. Four separated lanes. Ideal speed assumes lossless solid-sphere rolling. Extra contact means more than four contacts. Null crossing means none within duration.",
        "slopes": slopes,
        "pocket_protocol": "Four pure rolls from |x|=71 mm along the socket centerlines at 20 mm/s for 4 s. Still means within 4.5 mm, below deck rolling height by >0.3 mm, instantaneous planar speed <15 mm/s. Height error relative to a sphere tangent to all four slopes.",
        "pockets": seats,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = audit()
    with args.out.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
