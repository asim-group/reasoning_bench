"""Six identical-looking keys with independent vertical springs and a spherical probe."""

import xml.etree.ElementTree as ET
from math import cos, pi, sin, sqrt

from .layout import xy

STIFFNESS = (150.0, 240.0, 380.0, 600.0, 950.0, 1500.0)
KEY_MASS = 0.015
KEY_RADIUS = 0.013
TIP_RADIUS = 0.004

_TEAL = (0.135, 0.38, 0.37, 1)
_ORANGE = (1, 0.32, 0.045, 1)
_LAMP = (0.11, 0.22, 0.21, 1)

# Albedo, specular intensity and highlight sharpness for the live renderer.
_FINISHES = {
    "slate": ((0.255, 0.317, 0.355), 0.40, 0.36),
    "graphite": ((0.135, 0.155, 0.17), 0.36, 0.31),
    "ink": ((0.075, 0.085, 0.10), 0.18, 0.37),
    "rubber": ((0.065, 0.069, 0.075), 0.06, 0.25),
    "visor": ((0.078, 0.09, 0.107), 0.46, 0.6),
    "seam": ((0.32, 0.36, 0.385), 0.4, 0.36),
    "steel": ((0.655, 0.696, 0.71), 0.82, 0.45),
    "brass": ((0.79, 0.607, 0.365), 0.74, 0.42),
    "deck": ((0.934, 0.891, 0.790), 0.085, 0.18),
    "shell": ((0.79, 0.79, 0.756), 0.22, 0.31),
    "enamel": ((0.89, 0.255, 0.068), 0.44, 0.38),
}


def _vec(values):
    return " ".join(f"{n:.10g}" for n in values)


def _loft(asset, name, rings):
    """Join counterclockwise profiles specified in millimetres, from bottom to top."""
    n = len(rings[0])
    vertices = [point for ring in rings for point in ring]
    top = len(vertices) - n
    faces = []
    for base in range(0, top, n):
        for i in range(n):
            a, b = base + i, base + (i + 1) % n
            faces.extend(((a, b, b + n), (a, b + n, a + n)))
    for i in range(1, n - 1):
        faces.extend(((0, i + 1, i), (top, top + i, top + i + 1)))
    mesh = ET.SubElement(
        asset,
        "mesh",
        name=name,
        vertex=_vec(v * 0.001 for point in vertices for v in point),
        face=_vec(v for face in faces for v in face),
    )
    if name in ("bk_deck", "bk_pad"):
        width, depth = (118.4, 86.4) if name == "bk_deck" else (21, 21)
        mesh.set(
            "texcoord", _vec(v for x, y, _ in vertices for v in (x / width + 0.5, y / depth + 0.5))
        )


def _panel(asset, name, width, depth, radius, height, bevel):
    """Rounded rectangular billet with a narrow cut along each exposed edge."""
    rings = []
    for z, inset in ((0, bevel), (bevel, 0), (height - bevel, 0), (height, bevel)):
        points = []
        for corner, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for step in range(9):
                angle = (corner + step / 8) * pi / 2
                x = sx * (width / 2 - radius) + (radius - inset) * cos(angle)
                y = sy * (depth / 2 - radius) + (radius - inset) * sin(angle)
                points.append((x, y, z))
        rings.append(points)
    _loft(asset, name, rings)


def _turned(asset, name, profile, segments=64):
    angles = [i * 2 * pi / segments for i in range(segments)]
    rings = [[(r * cos(a), r * sin(a), z) for a in angles] for r, z in profile]
    _loft(asset, name, rings)


def _assets(asset):
    # Long, shallow streaks on the anodized plate. The matte insert has a much
    # finer isotropic grain. Both use a shared, layout-independent pattern.
    for finish, width, height, shade in (("slate", 48, 480, 0.86), ("deck", 112, 112, 0.93)):
        ET.SubElement(
            asset,
            "texture",
            type="2d",
            name="bk_" + finish + "_grain",
            builtin="flat",
            rgb1="1 1 1",
            mark="random",
            random="0.5",
            markrgb=_vec((shade,) * 3),
            width=str(width),
            height=str(height),
        )
    for name, (color, shine, focus) in _FINISHES.items():
        mat = ET.SubElement(
            asset,
            "material",
            name=name,
            rgba=_vec((*color, 1)),
            specular=str(shine),
            shininess=str(focus),
        )
        if name in ("slate", "deck"):
            mat.set("texture", "bk_" + name + "_grain")
    _panel(asset, "bk_base", 119, 87, 6, 8, 0.9)
    _panel(asset, "bk_inlay", 119.5, 87.5, 6, 0.8, 0.13)
    _panel(asset, "bk_frame", 120, 88, 6, 8.2, 0.7)
    _panel(asset, "bk_deck", 118.4, 86.4, 5.2, 0.6, 0.23)
    _panel(asset, "bk_display", 14.2, 7.3, 1.65, 0.46, 0.14)
    _turned(asset, "bk_bezel", [(16.2, 0), (16.2, 0.22), (15.8, 0.59), (15.3, 0.65)])
    _turned(
        asset,
        "bk_button",
        [(13.2, -2.0), (13.2, -0.5), (12.95, -0.05), (12.48, 0.19), (11.8, 0.26), (10.3, 0.26)],
    )
    _turned(
        asset,
        "bk_pad",
        [
            (10.5, 0.24),
            (10.45, 0.35),
            (10.2, 0.47),
            (9.9, 0.5),
            (9.5, 0.48),
            (8, 0.42),
            (6, 0.36),
            (2, 0.33),
        ],
    )
    _turned(asset, "bk_screw", [(2.25, 0), (2.18, 0.22), (1.92, 0.38)], 32)
    _turned(asset, "bk_socket", [(1.0, 0), (1.0, 0.1)], 6)
    _turned(
        asset,
        "bk_chuck",
        [(3.1, 20.5), (4.1, 21.7), (4.1, 26.4), (5.3, 27.8), (5.3, 33.25), (4.75, 34)],
    )


def _visual(body, kind, pos, size, finish, **attributes):
    if isinstance(finish, str):
        attributes["material"] = finish
    else:
        attributes["rgba"] = _vec(finish)
    if size is not None:
        attributes["size"] = _vec(size)
    ET.SubElement(
        body,
        "geom",
        type=kind,
        pos=_vec(pos),
        mass="0",
        contype="0",
        conaffinity="0",
        **attributes,
    )


def _part(body, name, pos, finish):
    _visual(body, "mesh", pos, None, finish, mesh="bk_" + name)


def _housing(world):
    _visual(world, "plane", (0, 0, -0.031), (0, 0, 0.01), (0.40, 0.385, 0.36, 1))
    _part(world, "base", (0, 0, -0.027), "graphite")
    _part(world, "inlay", (0, 0, -0.019), "brass")
    _part(world, "frame", (0, 0, -0.0182), "steel")
    _part(world, "deck", (0, 0, -0.01005), "slate")
    for sign in (-1, 1):
        x = sign * 0.054
        # Recessed cooling slots along the short sides.
        for i in range(-4, 5):
            _visual(
                world, "box", (sign * 0.06001, i * 0.005, -0.014), (0.00005, 0.0008, 0.00255), "ink"
            )
        for side in (-1, 1):
            y = side * 0.038
            _visual(world, "cylinder", (x, y, -0.029), (0.0043, 0.002), "rubber")
            _visual(world, "cylinder", (x, y, -0.00945), (0.00265, 0.00008), "ink")
            _part(world, "screw", (x, y, -0.00939), "steel")
            _part(world, "socket", (x, y, -0.00905), "ink")


def _label(world, i, x, y):
    """Seven-segment IDs and an activity lamp on the fixed housing."""
    y = -0.0388 if y < 0 else 0.0388
    _part(world, "display", (x, y, -0.00952), "visor")
    # Top, upper right, lower right, bottom, lower left, upper left, middle.
    segments = ((0, 2), (1, 1), (1, -1), (0, -2), (-1, -1), (-1, 1), (0, 0))
    for j in ("012345", "12", "01643", "01236", "5612", "05623")[i]:
        u, v = segments[int(j)]
        size = (0.0003, 0.00115, 0.00012) if u else (0.0013, 0.0003, 0.00012)
        _visual(world, "box", (x - 0.002 + u * 0.0016, y + v * 0.00135, -0.00912), size, "deck")
    _visual(world, "cylinder", (x + 0.0036, y, -0.0091), (0.00155, 0.00013), "seam")
    _visual(
        world, "cylinder", (x + 0.0036, y, -0.00902), (0.0012, 0.00015), _LAMP, name=f"lamp_{i}"
    )


def _key(world, index, stiffness):
    x, y = xy(index)
    name = f"key_{index}"
    _label(world, index, x, y)
    _part(world, "bezel", (x, y, -0.0095), "steel")
    _visual(world, "cylinder", (x, y, -0.00895), (0.0153, 0.00018), _TEAL, name=f"ring_{index}")
    _visual(world, "cylinder", (x, y, -0.00886), (0.0147, 0.00017), "rubber")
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
        material="graphite",
        contype="1",
        conaffinity="2",
    )
    _visual(body, "cylinder", (0, 0, -0.006), (0.0131, 0.0038), "seam")
    _visual(body, "cylinder", (0, 0, -0.0026), (0.01317, 0.00019), "brass")
    _part(body, "button", (0, 0, 0), "shell")
    _visual(body, "cylinder", (0, 0, 0.00022), (0.01075, 0.00007), "seam")
    _part(body, "pad", (0, 0, 0), "deck")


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
        material="enamel",
        contype="2",
        conaffinity="1",
    )
    _visual(body, "cylinder", (0, 0, 0.015), (0.0023, 0.009), "steel")
    _part(body, "chuck", (0, 0, 0), "graphite")
    for z in (0.0225, 0.0238, 0.0251):
        _visual(body, "cylinder", (0, 0, z), (0.0042, 0.00024), "seam")
    _visual(body, "cylinder", (0, 0, 0.0307), (0.00536, 0.00195), "enamel")
    _visual(body, "cylinder", (0, 0, 0.034), (0.00375, 0.00006), "brass")
    _visual(body, "cylinder", (0, 0, 0.03408), (0.0028, 0.00007), "ink")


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
        <quality offsamples="4" shadowsize="2048" numslices="64"/>
        <map znear=".01"/>
        <headlight diffuse=".08 .08 .08" ambient=".295 .30 .305" specular=".018 .018 .018"/>
      </visual>
      <default>
        <geom friction=".3 .001 .0001" condim="3" solref=".003 1" solimp=".985 .999 .0002"/>
      </default>
      <asset/>
      <worldbody>
        <light pos="-.21 -.19 .38" dir=".54 .48 -1" diffuse=".26 .235 .223"
               specular=".34 .325 .32" cutoff="42" attenuation="1 0 0"/>
        <light pos="-.09 -.12 .43" dir=".21 .28 -1" diffuse=".205 .19 .176"
               specular=".095 .09 .084" cutoff="42" castshadow="false" attenuation="1 0 0"/>
        <light pos=".22 .04 .3" dir="-.65 -.12 -1" diffuse=".124 .15 .18"
               specular=".30 .33 .38" castshadow="false" attenuation="1 0 0"/>
        <light pos="-.07 .32 .18" dir=".22 -1 -.56" diffuse=".075 .078 .08"
               specular=".55 .555 .55" castshadow="false" attenuation="1 0 0"/>
        <camera name="top" pos="0 0 .6" projection="orthographic" fovy=".144"/>
        <camera name="detail" pos=".071 -.26 .226" xyaxes=".965 .264 0 -.17 .62 .766" fovy="27"/>
      </worldbody>
      <actuator/>
    </mujoco>""")
    _assets(root.find("asset"))
    world = root.find("worldbody")
    _housing(world)
    for i in range(6):
        _key(world, i, STIFFNESS[layout.order.index(i)])
    _probe(world, root.find("actuator"))
    return ET.tostring(root, encoding="unicode")
