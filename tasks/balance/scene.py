"""A pendulum balance, a captive reference and three free, unmarked cubes."""

from math import cos, pi, radians, sin, tan
from pathlib import Path
from xml.etree import ElementTree as ET

from reasoning_bench.workbench import worktop

from .materials import add_assets, finish_materials

__all__ = [
    "HALF",
    "HOME",
    "LIMIT",
    "MAT_TOP",
    "PIVOT",
    "REFERENCE_X",
    "finish_materials",
    "xml",
]

PIVOT = (0, 0.1, 0.18)
LIMIT = radians(18)
MAT_TOP = 0.0085
HALF = 0.025
REFERENCE_X = -0.24
HOME = tuple((x, -0.15, HALF) for x in (-0.10, 0, 0.10))
# The arm uses bit 16. The beam and its underside can contact the hand,
# loose weights and the two stops. Only the underside touches the stops.
_SURFACE = (1, 2)
_CUBE = (2, 3)
_PAD = (4, 8 | 2 | 16)
_FRAME = (8, 4 | 2 | 16)
_MATERIALS = {
    "slate": (".14 .23 .29", 0.32),
    "ink": (".058 .097 .132", 0.18),
    "graphite": (".165 .235 .235", 0.10),
    "case": ("1 1 1", 0.10),
    "rubber": (".052 .070 .083", 0.05),
    "teal": (".033 .64 .58", 0.25),
    "brass": ("1 .75 .365", 0.45),
    "steel": (".60 .65 .67", 0.91),
    "ceramic": ("1 1 1", 0.035),
    "warning": ("1 .19 .032", 0.12),
    "cube": (".90 .93 .97", 0.51),
    "backdrop": (".87 .89 .92", 0.015),
}


def _vec(values):
    return " ".join(f"{n:.10g}" for n in values)


def _part(body, material, pos, size, *, kind="box", mass=0, contact=(0, 0), **attrs):
    ET.SubElement(
        body,
        "geom",
        type=kind,
        material=material,
        pos=_vec(pos),
        size=_vec(size),
        mass=str(mass),
        contype=str(contact[0]),
        conaffinity=str(contact[1]),
        **attrs,
    )


def _workshop(root):
    """Mount the workshop balance's drilled column and both moving cheeks.

    The 600 mm deck replaces the suspended pans. Widen the gap between the
    two plates for the pendulum, preserving each plate's original profile.
    """
    lab = ET.parse(Path(__file__).with_name("assets") / "workshop.xml")
    asset = root.find("asset")
    for part in lab.find("asset"):
        if part.get("name") != "pan_shell":
            asset.append(part)
    world = root.find("worldbody")
    column = lab.find(".//body[@name='standard']")
    column.set("pos", "0 .148 .025")
    world.append(column)
    # Keep the actual mass and inertia of the moving wood and hardware. Their
    # contacts are shielded by the deck. Only the mat and rails touch cubes.
    yoke = lab.find(".//body[@name='yoke']")
    yoke.set("pos", "0 0 -.020")
    for part in list(yoke):
        name = part.get("name")
        if part.tag != "geom" or name == "knife":
            yoke.remove(part)
            continue
        part.set("contype", "0")
        part.set("conaffinity", "0")
        if name.startswith("plate_"):
            part.set("pos", "0 -.027 0" if name == "plate_left" else "0 .027 0")
        if name.startswith("spacer_"):
            part.set("size", ".0125 .0245 .0125")
        if name.startswith("pin_"):
            part.set("size", ".003 .031")
            part.set("material", "steel")
    for x in (-0.137, 0.137):
        for material, radius, y in (("brass", 0.006, -0.030), ("steel", 0.0037, -0.0316)):
            _part(
                yoke,
                material,
                (x, y, -0.0005),
                (radius, 0.0009),
                kind="cylinder",
                euler=f"{pi / 2} 0 0",
            )
        _part(yoke, "ink", (x, -0.03255, -0.0005), (0.0026, 0.00015, 0.0005), euler="0 -.6 0")
    world.find("body[@name='beam']").append(yoke)


def _stand(world):
    # The plinth and the support behind the rotating parts are fixed to the world.
    _part(world, "ink", (0, 0.1, 0.01), (0.18, 0.09, 0.01), name="base", contact=_SURFACE)
    _part(world, "slate", (0, 0.1, 0.018), (0.178, 0.088, 0.0021))
    _part(world, "brass", (0, 0.01, 0.006), (0.172, 0.0002, 0.0007))
    _part(world, "steel", (0, 0.01, 0.018), (0.179, 0.00015, 0.00045))
    _part(world, "steel", (0, 0.148, 0.0225), (0.04, 0.04, 0.0025))
    _part(world, "ink", (0, 0.151, 0.18), (0.014, 0.013), kind="cylinder", euler=f"{pi / 2} 0 0")

    # Each rounded rubber tip makes a single normal contact with the beam.
    # At nominal travel, its centre is one radius below the underside
    # measured along the rotated beam normal. The pad compresses on impact.
    for sign in (-1, 1):
        for y in (0.026, 0.174):
            x = sign * 0.163
            _part(world, "ink", (x, y, 0.0204), (0.007, 0.0004), kind="cylinder")
            _part(world, "steel", (x, y, 0.0214), (0.005, 0.00065), kind="cylinder")
            _part(world, "ink", (x, y, 0.02215), (0.0031, 0.00055, 0.0001), euler="0 0 .7")
        x = sign * 0.164
        radius = 0.008
        z = PIVOT[2] - abs(x) * tan(LIMIT) - (0.0075 + radius) / cos(LIMIT)
        # Turned support with a shoulder and two adjustment collars.
        for material, r, center, length in (
            ("steel", 0.008, z / 2, z / 2),
            ("ink", 0.016, 0.022, 0.002),
            ("steel", 0.015, 0.026, 0.002),
            ("slate", 0.012, 0.037, 0.009),
            ("brass", 0.0122, 0.047, 0.001),
            ("ink", 0.010, 0.049, 0.001),
            ("slate", 0.011, z - 0.017, 0.003),
            ("brass", 0.0115, z - 0.013, 0.001),
            ("steel", 0.0115, z - 0.009, 0.003),
        ):
            _part(world, material, (x, 0.1, center), (r, length), kind="cylinder")
        _part(
            world, "steel", (x, 0.1, z - 0.005), (0.012, 0.016, 0.002), euler=f"0 {sign * LIMIT} 0"
        )
        _part(
            world,
            "rubber",
            (x, 0.1, z),
            (radius,),
            kind="sphere",
            contact=_PAD,
            condim="1",
            priority="2",
            solref=".006 1.7",
            solimp=".90 .90 .001",
            name="stop_left" if sign < 0 else "stop_right",
        )


def _dial(world, beam):
    # Fixed enamel face behind the beam. The needle pivots with the beam.
    _part(world, "slate", (0, 0.161, 0.235), (0.012, 0.010, 0.055))
    _part(world, "steel", (0, 0.151, 0.234), (0.008, 0.001, 0.040))
    _part(world, "ink", (0, 0.156, 0.294), (0.064, 0.008, 0.035))
    _part(world, "brass", (0, 0.1475, 0.294), (0.060, 0.0006, 0.031))
    _part(world, "ceramic", (0, 0.1465, 0.294), (0.058, 0.029, 0.0006), euler=f"{pi / 2} 0 0")
    for x in (-0.051, 0.051):
        _part(
            world,
            "steel",
            (x, 0.145, 0.272),
            (0.0024, 0.0008),
            kind="cylinder",
            euler=f"{pi / 2} 0 0",
        )
        _part(world, "ink", (x, 0.144, 0.272), (0.0016, 0.00025, 0.00035), euler="0 .7 0")

    for degree in range(-18, 19):
        theta = radians(degree)
        length = 0.014 if degree % 6 == 0 else 0.009 if degree % 3 == 0 else 0.005
        radius = 0.130 - length / 2
        _part(
            world,
            "teal" if degree == 0 else "ink",
            (radius * sin(theta), 0.1456, PIVOT[2] + radius * cos(theta)),
            (0.0009 if degree % 3 == 0 else 0.00045, 0.0003, length / 2),
            euler=f"0 {theta} 0",
        )
    _part(beam, "warning", (0, 0.042, 0.059), (0.0015, 0.001, 0.059), name="needle")
    for sign in (-1, 1):
        _part(
            beam,
            "warning",
            (sign * 0.0019, 0.042, 0.116),
            (0.0011, 0.001, 0.0043),
            euler=f"0 {-sign * 0.45} 0",
        )
    for radius, y, material in (
        (0.013, -0.036, "ink"),
        (0.010, -0.037, "steel"),
        (0.007, -0.038, "brass"),
        (0.003, -0.039, "ink"),
    ):
        _part(beam, material, (0, y, 0), (radius, 0.001), kind="cylinder", euler=f"{pi / 2} 0 0")
    _part(beam, "steel", (0, 0.04, 0), (0.007, 0.013), kind="cylinder", euler=f"{pi / 2} 0 0")


def _deck(beam):
    _part(beam, "slate", (0, 0, 0), (0.3, 0.035, 0.0075), contact=_FRAME, name="bar")
    _part(beam, "case", (0, -0.03505, 0), (0.3, 0.0075, 0.00005), euler=f"{pi / 2} 0 0")
    _part(
        beam,
        "graphite",
        (0, 0, 0.008),
        (0.3, 0.035, 0.0005),
        name="mat",
        contact=_SURFACE,
        friction="1.15 .001 .00001",
    )
    for side in (-1, 1):
        _part(
            beam,
            "ink",
            (0, side * 0.034, MAT_TOP + 0.002),
            (0.3, 0.001, 0.002),
            contact=_SURFACE,
            name="rail_front" if side < 0 else "rail_back",
        )
        _part(beam, "steel", (0, side * 0.034, 0.01255), (0.3, 0.00065, 0.00005))
        _part(beam, "steel", (side * 0.299, 0, 0), (0.001, 0.0351, 0.0076))
        for cm in range(1, 30):
            major = cm in (8, 16, 24)
            length = 0.014 if major else 0.007 if cm % 2 == 0 else 0.004
            x = side * cm / 100
            _part(
                beam,
                "brass" if major else "steel",
                (x, -0.03515, 0.0115 - length / 2),
                (0.0016 if major else 0.00065, 0.00015, length / 2),
            )
            if major:
                for edge in (-1, 1):
                    _part(
                        beam,
                        "brass",
                        (x, edge * 0.0275, MAT_TOP + 0.00005),
                        (0.0016, 0.0055, 0.00005),
                    )
                _part(beam, "teal", (x, 0, MAT_TOP + 0.0001), (0.004, 0.0001), kind="cylinder")


def _weight(body):
    """The collision box defines the mass. Housing and fill plug are cosmetic."""
    _part(body, "cube", (0, 0, 0), (0.025,), kind="mesh", mesh="weight_shell")
    for material, radius, z, depth in (
        ("rubber", 0.01035, 0.023, 0.00065),
        ("steel", 0.0095, 0.024, 0.00048),
        ("ink", 0.0078, 0.0245, 0.00005),
        ("brass", 0.0073, 0.02468, 0.0002),
    ):
        _part(body, material, (0, 0, z), (radius, depth), kind="cylinder")
    for x in (-0.0048, 0.0048):
        _part(body, "ink", (x, 0, 0.02494), (0.0013, 0.00005), kind="cylinder")


def _balance(world, layout):
    beam = ET.SubElement(world, "body", name="beam", pos=_vec(PIVOT))
    # Solid 350 g beam including glued mat and scale markings. No centring spring.
    inertia = [
        0.35 * (0.07**2 + 0.015**2) / 12,
        0.35 * (0.6**2 + 0.015**2) / 12,
        0.35 * (0.6**2 + 0.07**2) / 12,
    ]
    ET.SubElement(beam, "inertial", mass=".35", pos="0 0 0", diaginertia=_vec(inertia))
    ET.SubElement(
        beam,
        "joint",
        type="hinge",
        name="pivot",
        axis="0 1 0",
        damping=str(layout.damping),
    )
    _deck(beam)
    _dial(world, beam)
    _part(beam, "steel", (0, 0, -0.027), (0.006, 0.022), kind="cylinder")
    ballast = ET.SubElement(beam, "body", name="counterweight", pos="0 0 -.06")
    _part(
        ballast,
        "brass",
        (0, 0, 0),
        (0.025, 0.015),
        kind="cylinder",
        euler=f"{pi / 2} 0 0",
        mass=layout.counterweight,
        name="counterweight",
    )
    _part(ballast, "ink", (0, -0.015, 0), (0.016, 0.0007), kind="cylinder", euler=f"{pi / 2} 0 0")
    _part(ballast, "brass", (0, -0.016, 0), (0.012, 0.0006), kind="cylinder", euler=f"{pi / 2} 0 0")
    # A small piece of internal ballast can shift the zero of the scale.
    trim = ET.SubElement(beam, "body", name="trim", pos=_vec((layout.trim_x, 0, 0)))
    ET.SubElement(trim, "inertial", mass=".04", pos="0 0 0", diaginertia="2e-6 2e-6 2e-6")
    ref = ET.SubElement(beam, "body", name="reference", pos=_vec((REFERENCE_X, 0, MAT_TOP + HALF)))
    ET.SubElement(ref, "joint", type="slide", name="reference_slide", axis="1 0 0", range="0 .09")
    _weight(ref)
    # The slide constrains the captive weight relative to its parent deck.
    # Its opaque housing still collides with other weights, the arm and stops.
    _part(
        ref, "shell", (0, 0, 0), (HALF,) * 3, mass=layout.reference, name="reference", contact=_CUBE
    )


def xml(layout):
    """Build the physical rig. The controller adds the arm and gripper."""
    root = ET.fromstring("""
    <mujoco model="Balance">
      <compiler angle="radian" autolimits="true"/>
      <option timestep=".002" gravity="0 0 -9.81" cone="elliptic" impratio="10"
              integrator="implicitfast" tolerance="1e-10">
        <!-- The centre of the beam is fixed at the pivot. Use the actual
             inverse mass at each contact point, including its moment arm. -->
        <flag diagexact="enable"/>
      </option>
      <visual>
        <global offwidth="1440" offheight="1440"/>
        <quality offsamples="4" shadowsize="4096"/>
        <map znear=".0025" shadowclip=".17" shadowscale=".7"/>
        <headlight diffuse=".14 .15 .15" ambient=".37 .37 .37" specular=".14 .14 .14"/>
      </visual>
      <default>
        <geom friction=".95 .001 .00001" condim="4" solref=".004 1" solimp=".99 .999 .0004"/>
      </default>
      <asset><material name="shell" rgba="0 0 0 0"/></asset>
      <worldbody>
        <light type="directional" pos="-.42 -.61 1.15" dir=".51 .37 -1"
               diffuse=".29 .27 .24" specular=".78 .76 .69"/>
        <light type="directional" pos=".52 -.26 .87" dir="-.75 .31 -1"
               diffuse=".13 .15 .17" specular=".67 .75 .83" castshadow="false"/>
        <light type="directional" pos=".18 .5 .83" dir=".62 -.95 -1"
               diffuse=".18 .19 .20" specular=".60 .64 .68" castshadow="false"/>
        <light type="directional" pos="-.14 -.69 .18" dir=".09 .98 -.27"
               diffuse=".165 .157 .14" specular=".19 .18 .14" castshadow="false"/>
        <camera name="top" pos="0 -.75 .74" xyaxes="1 0 0 0 .6 .8"
                projection="orthographic" fovy=".68"/>
        <camera name="detail" pos=".39 -.99 .75"
                xyaxes=".94 .342 0 -.171 .47 .866" fovy="33"/>
        <geom type="plane" size="0 0 .01" name="table" contype="1" conaffinity="2"/>
        <geom type="box" pos="0 1 0" euler="1.570796327 0 0" size="2 1.5 .02" material="backdrop"
              contype="0" conaffinity="0"/>
      </worldbody>
      <actuator>
        <position name="reference_motor" joint="reference_slide" kp="9000" kv="50"
                  ctrlrange="0 .09"/>
      </actuator>
      <equality/>
    </mujoco>""")
    for name, (color, shine) in _MATERIALS.items():
        ET.SubElement(
            root.find("asset"),
            "material",
            name=name,
            rgba=color + " 1",
            specular=str(shine),
            shininess=".26" if name == "cube" else ".42",
        )
    world = root.find("worldbody")
    _stand(world)
    _balance(world, layout)
    _workshop(root)
    for i, (pos, mass) in enumerate(zip(HOME, layout.masses, strict=True)):
        cube = ET.SubElement(world, "body", name=f"cube{i}", pos=_vec(pos))
        ET.SubElement(cube, "freejoint", name=f"free{i}")
        _part(cube, "shell", (0, 0, 0), (HALF,) * 3, contact=_CUBE, name=f"cube{i}", mass=mass)
        _weight(cube)
    root = ET.fromstring(worktop(ET.tostring(root, encoding="unicode")))
    add_assets(root)
    return ET.tostring(root, encoding="unicode")
