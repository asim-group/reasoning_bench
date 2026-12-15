"""Parametric fixture in metres. Only the walls, base and two followers collide."""

from math import asin

import numpy as np

PITCH = 0.016
SPAN = 0.240
PIN = 0.0024
WALL = 0.002
INK = ".115 .165 .21 1"
METAL = ".52 .6 .65 1"
BRASS = ".84 .61 .28 1"
ORANGE = "1 .34 .035 1"
BLUE = ".035 .49 .99 1"


def pose(state):
    """Centre and yaw. A yaw change slightly shortens the projected x separation."""
    x, left, right = state
    return np.array(
        ((x - 3) * PITCH, (left + right - 4) * PITCH / 2, asin((right - left) * PITCH / SPAN))
    )


def _vec(nums):
    return " ".join(f"{n:.8g}" for n in nums)


def _geom(kind, pos, size, rgba, name="", mass=0):
    options = 'contype="0" conaffinity="0" group="2" mass="0"'
    if mass:
        options = (
            f'mass="{mass}" friction=".35 .001 .0001" solref=".003 1" '
            'solimp=".97 .995 .0003" contype="1" conaffinity="1"'
        )
    if name:
        options += f' name="{name}"'
    return f'<geom type="{kind}" pos="{_vec(pos)}" size="{_vec(size)}" rgba="{rgba}" {options}/>'


def walls(edges):
    """Centre and half-extent for each closed edge, including the perimeter."""
    p, h = PITCH, WALL / 2
    for side in (-1, 1):
        yield (side * 3.5 * p, 0), (h, 2.5 * p + h)
        yield (0, side * 2.5 * p), (3.5 * p + h, h)
    for x in range(7):
        for y in range(5):
            if x < 6 and ((x, y), (x + 1, y)) not in edges:
                yield ((x - 2.5) * p, (y - 2) * p), (h, p / 2 + h)
            if y < 4 and ((x, y), (x, y + 1)) not in edges:
                yield ((x - 3) * p, (y - 1.5) * p), (p / 2 + h, h)


def fixture(layout):
    parts = [_geom("box", (0, 0, -0.006), (0.189, 0.053, 0.006), INK, "base_plate", 0.4)]
    for sign, edges, color in ((-1, layout.left, ORANGE), (1, layout.right, BLUE)):
        dx = sign * SPAN / 2
        parts.append(_geom("box", (dx, 0, 0.00008), (0.057, 0.041, 0.00008), ".94 .90 .79 1"))
        parts.append(_geom("box", (dx, -0.0465, 0.0002), (0.056, 0.0006, 0.0002), color))
        for x in (-0.062, 0.062):
            for y in (-0.046, 0.046):
                parts.append(_geom("cylinder", (dx + x, y, 0.0001), (0.002, 0.0003), METAL))
                parts.append(_geom("box", (dx + x, y, 0.0005), (0.00126, 0.00026, 0.0001), INK))
        for x in range(-3, 4):
            for y in range(-2, 3):
                goal = (x, y) == (3, 0)
                parts.append(
                    _geom(
                        "cylinder",
                        (dx + x * PITCH, y * PITCH, 0.00024),
                        (0.006 if goal else 0.00065, 0.00008),
                        ".025 .74 .39 1" if goal else ".59 .55 .46 1",
                    )
                )
        for k, ((x, y), (a, b)) in enumerate(walls(edges)):
            parts.append(
                _geom(
                    "box",
                    (dx + x, y, 0.006),
                    (a, b, 0.006),
                    ".16 .215 .26 1",
                    f"wall_{sign}_{k}",
                    0.001,
                )
            )
    return "".join(parts)


def bridge():
    """Mount in a body located at the board surface with local Z pointing up."""
    parts = [
        _geom("box", (0, 0, 0.024), (0.12, 0.0025, 0.0025), ".71 .78 .82 .58"),
        _geom("box", (0, 0, 0.024), (0.055, 0.003, 0.003), METAL),
        _geom("cylinder", (0, 0, 0.024), (0.011, 0.005), BRASS),
        _geom("cylinder", (0, 0, 0.031), (0.008, 0.004), INK),
    ]
    for dx, name, color in ((-0.12, "left", ORANGE), (0.12, "right", BLUE)):
        parts.append(_geom("capsule", (dx, 0, 0.0142), (PIN, 0.0098), METAL, "pin_" + name, 0.012))
        parts.append(_geom("cylinder", (dx, 0, 0.024), (0.0062, 0.0036), INK))
        parts.append(_geom("cylinder", (dx, 0, 0.028), (0.0053, 0.0017), color))
    return "".join(parts)


def _covers(layout, mode):
    if mode == "none":
        return ""
    from .covers import make_covers

    parts = []
    for i, (x, y, a, b) in enumerate(make_covers(layout, mode)):
        # Non-colliding opaque plates above the moving bridge.
        parts.append(_geom("box", (x, y, 0.043), (a, b, 0.001), ".10 .22 .31 1", f"cover_{i}"))
        for sign in (-1, 1):
            parts.append(
                _geom(
                    "box",
                    (x, y + sign * (b - 0.0006), 0.0441),
                    (a, 0.0005, 0.0001),
                    ".21 .75 .72 1",
                )
            )
    return "".join(parts)


def xml(layout, occlusion="none"):
    return f"""<mujoco model="Linked Mazes">
    <compiler angle="radian"/>
    <option timestep=".001" integrator="implicitfast" cone="elliptic" tolerance="1e-10"/>
    <visual>
        <global offwidth="1440" offheight="810"/>
        <quality offsamples="4" shadowsize="2048"/>
        <map znear=".005"/>
        <headlight diffuse=".38 .38 .38" ambient=".51 .51 .51" specular=".05 .05 .05"/>
    </visual>
    <worldbody>
        <light pos="-.23 -.32 .96" dir=".18 .24 -1" diffuse=".29 .29 .29"
               specular=".16 .16 .16" cutoff="42" attenuation="1 0 0"/>
        <camera name="top" pos="0 0 .58" projection="orthographic" fovy=".14"/>
        <camera name="detail" pos="0 -.4 .50" xyaxes="1 0 0 0 .78 .625" fovy="21"/>
        <geom type="plane" size=".8 .6 .01" pos="0 0 -.0121" rgba=".34 .40 .46 1"
              contype="0" conaffinity="0"/>
        {fixture(layout)}{_covers(layout, occlusion)}
        <body name="carriage">
            <inertial pos="0 0 .024" mass=".12" diaginertia=".0001 .00082 .00082"/>
            <joint name="x" type="slide" axis="1 0 0"/>
            <joint name="y" type="slide" axis="0 1 0"/>
            <joint name="yaw" type="hinge" axis="0 0 1"/>
            {bridge()}
        </body>
    </worldbody>
    <actuator>
        <position joint="x" kp="900" kv="21" forcerange="-6 6"/>
        <position joint="y" kp="900" kv="21" forcerange="-6 6"/>
        <position joint="yaw" kp="8" kv=".17" forcerange="-.50 .50"/>
    </actuator>
    </mujoco>"""
