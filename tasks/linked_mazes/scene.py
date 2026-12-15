"""Parametric fixture in metres. Only the walls, base and two followers collide."""

from functools import cache
from math import asin, cos, pi, sin

import numpy as np

PITCH = 0.016
SPAN = 0.240
PIN = 0.0024
WALL = 0.002

# Base colour, specular fraction and shininess. The deck stays legible in shade.
_FINISHES = {
    "ink": (".075 .118 .161", ".21", ".48"),
    "slate": (".14 .218 .286", ".34", ".49"),
    "graphite": (".122 .142 .156", ".31", ".38"),
    "rubber": (".046 .055 .071", ".075", ".22"),
    "steel": (".546 .606 .664", ".69", ".37"),
    "shell": (".428 .5 .57", ".57", ".29"),
    "brass": (".8 .55 .225", ".69", ".37"),
    "enamel": ("1 .326 .023", ".55", ".54"),
    "cobalt": (".035 .46 .96", ".55", ".54"),
    "teal": (".115 .692 .653", ".25", ".41"),
    "deck": (".915 .867 .768", ".04", ".26"),
    "dot": (".56 .507 .44", ".06", ".28"),
    "goal": (".04 .693 .345", ".27", ".47"),
}


def pose(state):
    """Centre and yaw. A yaw change slightly shortens the projected x separation."""
    x, left, right = state
    return np.array(
        ((x - 3) * PITCH, (left + right - 4) * PITCH / 2, asin((right - left) * PITCH / SPAN))
    )


def _vec(nums):
    return " ".join(f"{n:.8g}" for n in nums)


def _blank(name, half_x, half_y, height, radius, bevel):
    """Convex rounded stock with a chamfer around both faces. Dimensions in mm."""
    vertices = []
    for z, inset in ((0, bevel), (bevel, 0), (height - bevel, 0), (height, bevel)):
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for step in range(9):
                angle = (i + step / 8) * pi / 2
                x = sx * (half_x - radius) + (radius - inset) * cos(angle)
                y = sy * (half_y - radius) + (radius - inset) * sin(angle)
                vertices.extend((x, y, z))
    return f'<mesh name="{name}" scale=".001 .001 .001" vertex="{_vec(vertices)}"/>'


@cache
def _assets():
    materials = "".join(
        f'<material name="{name}" rgba="{rgb} 1" specular="{shine}" shininess="{gloss}"/>'
        for name, (rgb, shine, gloss) in _FINISHES.items()
    )
    return materials + "".join(
        (
            _blank("foot", 188, 52, 2, 6, 0.6),
            _blank("housing", 189, 53, 10, 7, 1.4),
            _blank("inlay", 188.85, 52.85, 1, 6.85, 0.24),
            _blank("rim", 59.4, 43.4, 2.8, 2.2, 0.68),
            _blank("centre", 54, 43, 1.8, 4, 0.52),
            _blank("rail", 120, 0.84, 5, 0.64, 0.31),
            _blank("sleeve", 17.5, 3.8, 7, 1.2, 0.74),
            _button(),
        )
    )


def _button():
    """Turned enamel cap with a rounded shoulder and a shallow crown, in mm."""
    profile = ((4.87, 0), (4.87, 0.82), (4.72, 1.14), (4.28, 1.47), (3.4, 1.71), (1.7, 1.88))
    vertices = []
    for radius, height in profile:
        for i in range(40):
            angle = i * pi / 20
            vertices.extend((radius * cos(angle), radius * sin(angle), height))
    return f'<mesh name="button" scale=".001 .001 .001" vertex="{_vec(vertices)}"/>'


def _trim(mesh, pos, material):
    return (
        f'<geom type="mesh" mesh="{mesh}" pos="{_vec(pos)}" material="{material}" '
        'contype="0" conaffinity="0" group="2" mass="0"/>'
    )


def _geom(kind, pos, size, material, name="", mass=0):
    options = 'contype="0" conaffinity="0" group="2" mass="0"'
    if mass:
        options = (
            f'mass="{mass}" friction=".35 .001 .0001" solref=".003 1" '
            'solimp=".97 .995 .0003" contype="1" conaffinity="1"'
        )
    if name:
        options += f' name="{name}"'
    finish = f'material="{material}"' if material else 'rgba="0 0 0 0"'
    return f'<geom type="{kind}" pos="{_vec(pos)}" size="{_vec(size)}" {finish} {options}/>'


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


def _fastener(x, y, z):
    """Recess, bright rim and dark drive slot."""
    return "".join(
        (
            _geom("cylinder", (x, y, z), (0.00265, 0.00013), "rubber"),
            _geom("cylinder", (x, y, z + 0.00012), (0.00213, 0.00017), "steel"),
            _geom("cylinder", (x, y, z + 0.00031), (0.00176, 0.00006), "shell"),
            _geom("box", (x, y, z + 0.00038), (0.00129, 0.00034, 0.00005), "ink"),
        )
    )


def fixture(layout):
    parts = [
        # Preserve the exact collision box under the rounded visual housing.
        _geom("box", (0, 0, -0.006), (0.189, 0.053, 0.006), None, "base_plate", 0.4),
        _trim("foot", (0, 0, -0.012), "rubber"),
        _trim("housing", (0, 0, -0.0105), "ink"),
        _trim("inlay", (0, 0, -0.0097), "shell"),
        _trim("centre", (0, 0, -0.0018), "graphite"),
    ]
    # Etched scales on opposite edges of the central travel plate.
    for sign in (-1, 1):
        for n in range(-12, 13):
            length = 0.003 if n % 4 == 0 else 0.00125
            parts.append(
                _geom(
                    "box",
                    (n * PITCH / 4, sign * (0.040 - length / 2), 0.00005),
                    (0.00018 if n else 0.00033, length / 2, 0.00004),
                    "brass" if n == 0 else "shell",
                )
            )
    for sign, edges, color in ((-1, layout.left, "enamel"), (1, layout.right, "cobalt")):
        dx = sign * SPAN / 2
        parts.append(_trim("rim", (dx, 0, -0.00276), "shell"))
        parts.append(_geom("box", (dx, 0, 0.00008), (0.057, 0.041, 0.00008), "deck"))
        parts.append(_geom("box", (dx, -0.0475, -0.0004), (0.052, 0.00095, 0.0001), "rubber"))
        parts.append(_geom("box", (dx, -0.0475, -0.00024), (0.0516, 0.00058, 0.0001), color))
        for x in (-0.0625, 0.0625):
            for y in (-0.0465, 0.0465):
                parts.append(_fastener(dx + x, y, -0.00045))
        for x in range(-3, 4):
            for y in range(-2, 3):
                if (x, y) == (3, 0):
                    for i, (radius, finish) in enumerate(
                        ((0.006, "ink"), (0.00543, "goal"), (0.00145, "deck"))
                    ):
                        parts.append(
                            _geom(
                                "cylinder",
                                (dx + x * PITCH, 0, 0.00021 + i * 0.0001),
                                (radius, 0.00005),
                                finish,
                            )
                        )
                else:
                    parts.append(
                        _geom(
                            "cylinder",
                            (dx + x * PITCH, y * PITCH, 0.00024),
                            (0.00065, 0.00008),
                            "dot",
                        )
                    )
        for k, ((x, y), (a, b)) in enumerate(walls(edges)):
            parts.append(
                _geom(
                    "box",
                    (dx + x, y, 0.006),
                    (a, b, 0.006),
                    "slate",
                    f"wall_{sign}_{k}",
                    0.001,
                )
            )
    return "".join(parts)


def bridge():
    """Mount in a body located at the board surface with local Z pointing up."""
    parts = [
        # A slot through the crossbar leaves the goal visible below the rails.
        _trim("rail", (0, -0.00166, 0.0215), "steel"),
        _trim("rail", (0, 0.00166, 0.0215), "steel"),
        _trim("sleeve", (0, 0, 0.0205), "shell"),
        _geom("cylinder", (0, 0, 0.024), (0.0115, 0.0046), "graphite"),
        _geom("cylinder", (0, 0, 0.0274), (0.011, 0.00215), "brass"),
        _geom("cylinder", (0, 0, 0.0303), (0.0093, 0.0008), "steel"),
        _geom("cylinder", (0, 0, 0.0328), (0.0083, 0.002), "graphite"),
        _geom("cylinder", (0, 0, 0.03486), (0.005, 0.0001), "rubber"),
        _geom("cylinder", (0, 0, 0.03499), (0.0038, 0.0001), "brass"),
    ]
    for dx, name, color in ((-0.12, "left", "enamel"), (0.12, "right", "cobalt")):
        parts.append(_fastener(dx * 0.118, 0, 0.02755))
        parts.append(
            _geom("capsule", (dx, 0, 0.0142), (PIN, 0.0098), "steel", "pin_" + name, 0.012)
        )
        for radius, z, half, finish in (
            (0.00345, 0.0186, 0.0016, "brass"),
            (0.0058, 0.0208, 0.0007, "steel"),
            (0.0062, 0.024, 0.0029, "ink"),
            (0.00603, 0.0269, 0.00048, "steel"),
            (0.00528, 0.02746, 0.00033, "graphite"),
        ):
            parts.append(_geom("cylinder", (dx, 0, z), (radius, half), finish))
        parts.append(_trim("button", (dx, 0, 0.0277), color))
    return "".join(parts)


def _covers(layout, mode):
    if mode == "none":
        return ""
    from .covers import make_covers

    parts = []
    for i, (x, y, a, b) in enumerate(make_covers(layout, mode)):
        # Non-colliding opaque plates above the moving bridge.
        parts.append(_geom("box", (x, y, 0.043), (a, b, 0.001), "slate", f"cover_{i}"))
        for sign in (-1, 1):
            parts.append(
                _geom(
                    "box",
                    (x, y + sign * (b - 0.0006), 0.0441),
                    (a, 0.0005, 0.0001),
                    "teal",
                )
            )
    return "".join(parts)


def xml(layout, occlusion="none"):
    return f"""<mujoco model="Linked Mazes">
    <compiler angle="radian"/>
    <option timestep=".001" integrator="implicitfast" cone="elliptic" tolerance="1e-10"/>
    <visual>
        <global offwidth="1440" offheight="810"/>
        <quality offsamples="4" shadowsize="4096" numslices="48"/>
        <map znear=".003" shadowclip=".65"/>
        <headlight diffuse=".11 .11 .11" ambient=".34 .345 .36" specular=".065 .065 .065"/>
    </visual>
    <asset>{_assets()}</asset>
    <worldbody>
        <light type="directional" pos="-.3 -.24 .78" dir=".3 .25 -1" diffuse=".36 .33 .29"
               specular=".46 .43 .4" attenuation="1 0 0"/>
        <light pos=".2 .28 .46" dir="-.2 -.24 -.46" diffuse=".15 .165 .194"
               specular=".45 .485 .54" attenuation="1 0 0" castshadow="false" cutoff="65"/>
        <light pos="-.32 .54 .36" dir=".32 -.54 -.36" diffuse=".157 .18 .216"
               specular=".86 .88 .95" attenuation="1 0 0" castshadow="false" cutoff="70"/>
        <light pos=".38 -.52 .42" dir="-.38 .52 -.42" diffuse=".121 .109 .098"
               specular=".58 .55 .51" attenuation="1 0 0" castshadow="false" cutoff="70"/>
        <camera name="top" pos="0 0 .58" projection="orthographic" fovy=".14"/>
        <camera name="detail" pos="0 -.4 .50" xyaxes="1 0 0 0 .78 .625" fovy="21"/>
        <geom type="plane" size="0 0 .01" pos="0 0 -.0121" rgba=".34 .40 .46 1"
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
