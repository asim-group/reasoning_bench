"""Measure the rolling cost of one coplanar seam on a fixed deck.

    python -m tools.check_deck_seams --out runs/seams.json

Both specimens use the solver, deck and solid marble from Escapement seed 0.
Clip a 24 mm square around the joint between deck_1 and deck_3 at (-78,-54)
mm. For the control, replace only the two adjoining boxes by one identical
outer volume. Remove the robot, walls and holes and clamp the specimens.
The third treatment selects the supporting face of the union. There are
no controller commands, benchmark episodes or scores in this experiment.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from marble_maze.deck import UnionDeck
from marble_maze.layout import pair
from marble_maze.scene import xml


@lru_cache(maxsize=1)
def source():
    return xml(pair(0, maze="escapement")[0])


def fixture(split, slope_rad, start_mm):
    """Build an isolated fixed plate using the native material and collision masks."""
    root = ET.fromstring(source())
    world = root.find("worldbody")
    ball = world.find("body[@name='ball']")
    slabs = [world.find(f".//geom[@name='deck_{i}']") for i in (1, 3)]
    world.clear()
    plate = ET.SubElement(world, "body", name="plate", axisangle=f"0 1 0 {slope_rad}")
    for i, slab in enumerate(slabs):
        center = np.fromstring(slab.get("pos"), sep=" ")
        size = np.fromstring(slab.get("size"), sep=" ")
        # Check that the selected patch lies on the original slabs. Only trim
        # their outer edges. The common edge remains exactly at local x = 0.
        sign = 2 * i - 1
        corner = np.array([-0.078 + sign * 0.006, -0.054])
        if (
            abs(center[0] - sign * size[0] + 0.078) > 1e-12
            or center[2] + size[2] != 0
            or np.any(abs(center[:2] - corner) + [0.006, 0.012] > size[:2] + 1e-12)
        ):
            raise ValueError("Selected deck seam changed")
        if split or i == 0:
            x, half = (sign * 0.006, 0.006) if split else (0, 0.012)
            slab.set("pos", f"{x} 0 {center[2]}")
            slab.set("size", f"{half} .012 {size[2]}")
            plate.append(slab)
    radius = float(ball.find("geom").get("size"))
    c, s = np.cos(slope_rad), np.sin(slope_rad)
    tangent = np.array([c, 0, -s])
    normal = np.array([s, 0, c])
    ball.set("pos", " ".join(map(str, tangent * start_mm / 1000 + normal * radius)))
    world.append(ball)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), tangent


def sample(split, dt_ms, speed_mm_s, slope_rad=0.0, *, union=False):
    """Launch a rolling sphere on the level, or release it from rest downhill."""
    if dt_ms not in (1, 0.5, 0.25) or (slope_rad and speed_mm_s):
        raise ValueError("Expected 1, 0.5 or 0.25 ms and one launch condition")
    start = -1.5 if slope_rad else -4.0
    m, tangent = fixture(split, slope_rad, start)
    surface = UnionDeck(m) if union else None
    normal = np.array([np.sin(slope_rad), 0, np.cos(slope_rad)])
    m.opt.timestep = dt_ms / 1000
    d = mj.MjData(m)
    if not slope_rad:
        # Settle the normal load on level ground before imparting pure roll.
        mj.mj_step(m, d, nstep=round(50 / dt_ms))
        d.qvel[0] = speed_mm_s / 1000
        d.qvel[4] = d.qvel[0] / m.geom("marble").size[0]
    both = loaded = 0
    max_normal_x = 0.0
    crossing = None
    force = np.empty(6)
    for i in range(round((1000 if slope_rad else 200) / dt_ms)):
        if surface is not None:
            p = d.qpos[:3]
            surface.select(np.array([tangent @ p, p[1], normal @ p]))
        mj.mj_step(m, d)
        x = 1000 * (tangent @ d.qpos[:3])
        if crossing is None and x >= 0:
            crossing = (i + 1) * dt_ms
        if d.ncon == 2:
            both += 1
            count = 0
            for j, contact in enumerate(d.contact):
                mj.mj_contactForce(m, d, j, force)
                if force[0] > 0:
                    count += 1
                    max_normal_x = max(max_normal_x, abs(contact.frame[:3] @ tangent))
            loaded += count == 2
        if d.warning.number.any() or d.xfrc_applied.any() or d.qfrc_applied.any() or abs(x) > 11:
            raise ValueError("Invalid dynamics, external force or motion beyond the plate")
    return {
        "end_x_mm": round(float(x), 5),
        "end_speed_mm_s": round(float(1000 * (tangent @ d.qvel[:3])), 5),
        "first_cross_ms": crossing,
        "dual_contact_ms": both * dt_ms,
        "both_loaded_ms": loaded * dt_ms,
        "max_tangential_normal_component": round(float(max_normal_x), 6),
    }


def audit():
    m, _ = fixture(True, 0, -4)
    geom = m.geom("deck_1")
    rows = []
    for speed, slope in ((30, 0.0), (50, 0.0), (0, 0.001)):
        for dt in (1, 0.5, 0.25):
            whole, split = [sample(parts, dt, speed, slope) for parts in (False, True)]
            rows.append(
                {
                    "step_ms": dt,
                    "launch_mm_s": speed,
                    "incline_rad": slope,
                    "single": whole,
                    "split": split,
                    "union": sample(True, dt, speed, slope, union=True),
                    "extra_speed_loss_mm_s": round(
                        whole["end_speed_mm_s"] - split["end_speed_mm_s"], 5
                    ),
                }
            )
    return {
        "scope": "Fixed 24 mm square from Escapement deck_1 and deck_3. One box vs two coplanar halves. No arm, holes, gate, controller or scores. This isolates a contact artifact without establishing its contribution to a full trajectory.",
        "conditions": "Level rolls launch at x = -4 mm for 200 ms. Inclined rolls start at rest at x = -1.5 mm for 1 s. Positive x points downhill. The seam lies at x = 0. Speeds are signed. Null crossing means no crossing in that interval.",
        "mujoco": mj.__version__,
        "gravity_m_s2": m.opt.gravity.tolist(),
        "marble_mass_kg": float(m.body("ball").mass[0]),
        "marble_radius_m": float(m.geom("marble").size[0]),
        "contact": {
            "condim": int(geom.condim[0]),
            "friction": geom.friction.tolist(),
            "solref": geom.solref.tolist(),
            "solimp": geom.solimp.tolist(),
        },
        "runs": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = audit()
    with args.out.open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
