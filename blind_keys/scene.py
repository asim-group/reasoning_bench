"""Six identical-looking keys with independent vertical springs and a spherical probe."""

import xml.etree.ElementTree as ET
from math import sqrt

from .layout import xy

STIFFNESS = (150.0, 240.0, 380.0, 600.0, 950.0, 1500.0)
KEY_MASS = 0.015
KEY_RADIUS = 0.013
TIP_RADIUS = 0.004

_CASE = (0.093, 0.15, 0.205, 1)
_INK = (0.033, 0.058, 0.079, 1)
_STEEL = (0.68, 0.76, 0.80, 1)
_BRASS = (0.85, 0.63, 0.32, 1)
_IVORY = (0.88, 0.856, 0.779, 1)
_TEAL = (0.043, 0.60, 0.59, 1)
_ORANGE = (1, 0.29, 0.047, 1)
_LAMP = (0.24, 0.36, 0.4, 1)


def _vec(values):
    return " ".join(f"{n:.10g}" for n in values)


def _visual(body, kind, pos, size, rgba, **attributes):
    ET.SubElement(
        body,
        "geom",
        type=kind,
        pos=_vec(pos),
        size=_vec(size),
        rgba=_vec(rgba),
        mass="0",
        contype="0",
        conaffinity="0",
        **attributes,
    )


def _housing(world):
    _visual(world, "plane", (0, 0, -0.031), (0.4, 0.4, 0.01), (0.33, 0.39, 0.46, 1))
    for z, h, color in ((-0.023, 0.004, _INK), (-0.0184, 0.0006, _BRASS), (-0.0139, 0.0039, _CASE)):
        _visual(world, "box", (0, 0, z), (0.060, 0.044, h), color)
    for sign in (-1, 1):
        x = sign * 0.055
        _visual(world, "box", (x, 0, -0.0099), (0.0003, 0.027, 0.0001), _TEAL)
        for side in (-1, 1):
            y = side * 0.039
            _visual(world, "cylinder", (x, y, -0.029), (0.0038, 0.002), _INK)
            _visual(world, "cylinder", (x, y, -0.0099), (0.0027, 0.00012), _INK)
            _visual(world, "cylinder", (x, y, -0.0097), (0.002, 0.00015), _BRASS)
            _visual(world, "box", (x, y, -0.0095), (0.0013, 0.00022, 0.0001), _INK, euler="0 0 .76")


def _label(world, i, x, y):
    """Seven-segment IDs and an activity lamp on the fixed housing."""
    y = -0.0388 if y < 0 else 0.0388
    _visual(world, "box", (x, y, -0.0099), (0.007, 0.0038, 0.00012), _INK)
    # Top, upper right, lower right, bottom, lower left, upper left, middle.
    segments = ((0, 2), (1, 1), (1, -1), (0, -2), (-1, -1), (-1, 1), (0, 0))
    for j in ("012345", "12", "01643", "01236", "5612", "05623")[i]:
        u, v = segments[int(j)]
        size = (0.0003, 0.00115, 0.00012) if u else (0.0013, 0.0003, 0.00012)
        _visual(world, "box", (x - 0.002 + u * 0.0016, y + v * 0.00135, -0.0096), size, _IVORY)
    _visual(
        world, "cylinder", (x + 0.0036, y, -0.0096), (0.00125, 0.00015), _LAMP, name=f"lamp_{i}"
    )


def _key(world, index, stiffness):
    x, y = xy(index)
    name = f"key_{index}"
    _label(world, index, x, y)
    _visual(world, "cylinder", (x, y, -0.0098), (0.0158, 0.00022), _TEAL, name=f"ring_{index}")
    _visual(world, "cylinder", (x, y, -0.0095), (0.015, 0.00022), _INK)
    body = ET.SubElement(world, "body", name=name, pos=_vec((x, y, 0)), gravcomp="1")
    ET.SubElement(
        body,
        "joint",
        name=name,
        type="slide",
        axis="0 0 1",
        range="-.009 .001",
        stiffness=str(stiffness),
        damping=str(2 * sqrt(KEY_MASS * stiffness)),
        solreflimit=".003 1",
    )
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="cylinder",
        pos="0 0 -.005",
        size=_vec((KEY_RADIUS, 0.005)),
        mass=str(KEY_MASS),
        rgba=_vec(_IVORY),
        contype="1",
        conaffinity="2",
    )
    _visual(body, "cylinder", (0, 0, -0.006), (0.0131, 0.0038), _STEEL)
    _visual(body, "cylinder", (0, 0, -0.0025), (0.01315, 0.00045), _TEAL)
    _visual(body, "cylinder", (0, 0, 0.00004), (0.0104, 0.00004), _STEEL)
    _visual(body, "cylinder", (0, 0, 0.00011), (0.00995, 0.00004), _IVORY)


def _probe(world, motors):
    body = ET.SubElement(world, "body", name="carriage", gravcomp="1")
    ET.SubElement(body, "inertial", pos="0 0 .017", mass=".08", diaginertia=".00001 .00001 .00001")
    for name, axis in zip("xyz", ("1 0 0", "0 1 0", "0 0 1"), strict=True):
        ET.SubElement(body, "joint", name=name, type="slide", axis=axis)
        ET.SubElement(motors, "position", name=name, joint=name, kp="1800", kv="25")
    ET.SubElement(
        body,
        "geom",
        name="tip",
        type="sphere",
        pos=_vec((0, 0, TIP_RADIUS)),
        size=str(TIP_RADIUS),
        rgba=_vec(_ORANGE),
        contype="2",
        conaffinity="1",
    )
    _visual(body, "cylinder", (0, 0, 0.017), (0.0023, 0.011), _STEEL)
    _visual(body, "cylinder", (0, 0, 0.026), (0.0038, 0.004), _INK)
    _visual(body, "cylinder", (0, 0, 0.031), (0.0053, 0.003), _ORANGE)
    _visual(body, "cylinder", (0, 0, 0.033), (0.0026, 0.00105), _INK)


def highlight(model, data):
    """Show contact on the housing without revealing the stiffness assignment."""
    tip = model.geom("tip").id
    touched = {b if a == tip else a for a, b in data.contact.geom if tip in (a, b)}
    for index in range(6):
        active = model.geom(f"key_{index}").id in touched
        model.geom(f"ring_{index}").rgba[:] = _ORANGE if active else _TEAL
        model.geom(f"lamp_{index}").rgba[:] = _ORANGE if active else _LAMP


def xml(layout):
    """Return a standalone MJCF. Only key spring and damping values vary by assignment."""
    root = ET.fromstring("""
    <mujoco model="Blind Keys">
      <compiler angle="radian" autolimits="true"/>
      <option timestep=".001" integrator="implicitfast" cone="elliptic" tolerance="1e-10"/>
      <visual>
        <global offwidth="1280" offheight="1280"/>
        <quality offsamples="4" shadowsize="2048"/>
        <map znear=".01"/>
        <headlight diffuse=".27 .27 .27" ambient=".51 .51 .51" specular=".11 .11 .11"/>
      </visual>
      <default>
        <geom friction=".3 .001 .0001" condim="3" solref=".003 1" solimp=".985 .999 .0002"/>
      </default>
      <worldbody>
        <light pos="-.11 -.16 .45" dir=".22 .32 -1" diffuse=".29 .28 .26"
               specular=".35 .34 .28" cutoff="42" attenuation="1 0 0"/>
        <light pos=".25 .21 .4" dir="-.5 -.5 -1" diffuse=".08 .10 .13"
               specular=".16 .21 .24" castshadow="false" attenuation="1 0 0"/>
        <camera name="top" pos="0 0 .6" projection="orthographic" fovy=".144"/>
        <camera name="detail" pos=".071 -.26 .226" xyaxes=".965 .264 0 -.17 .62 .766" fovy="27"/>
      </worldbody>
      <actuator/>
    </mujoco>""")
    world = root.find("worldbody")
    _housing(world)
    for i in range(6):
        _key(world, i, STIFFNESS[layout.order.index(i)])
    _probe(world, root.find("actuator"))
    return ET.tostring(root, encoding="unicode")
