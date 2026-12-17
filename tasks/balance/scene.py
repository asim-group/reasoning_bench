"""A pendulum balance, a captive reference and three free, unmarked cubes."""

from math import cos, pi, radians, sin, tan
from pathlib import Path
from xml.etree import ElementTree as ET

from reasoning_bench.workbench import worktop

PIVOT = (0, 0.1, 0.18)
LIMIT = radians(18)
_SNUBBER_START = radians(12)
MAT_TOP = 0.0085
HALF = 0.025
REFERENCE_X = -0.24
HOME = tuple((x, -0.15, HALF) for x in (-0.10, 0, 0.10))
# Collision masks separate the two rubber stops from the cube contact surfaces.
_SURFACE = (1, 2)
_CUBE = (2, 3)
_PAD = (4, 8)
_FRAME = (8, 4)
_MATERIALS = {
    "slate": (".13 .21 .27", 0.25),
    "ink": (".058 .097 .132", 0.18),
    "graphite": (".116 .17 .175", 0.06),
    "rubber": (".052 .070 .083", 0.05),
    "teal": (".033 .64 .58", 0.25),
    "brass": (".87 .60 .26", 0.53),
    "steel": (".59 .68 .71", 0.60),
    "ceramic": (".94 .91 .80", 0.04),
    "warning": ("1 .19 .032", 0.12),
    "shell": (".64 .64 .64", 0.025),
    "backdrop": (".55 .60 .64", 0.06),
}


def bumper_torque(angle, speed):
    """Return passive end-stop torque in N·m for radians and radians/s.

    A progressive damper absorbs energy in the last six degrees of outward
    travel. It contributes no static torque and disengages on the return.
    """
    if angle * speed <= 0 or abs(angle) <= _SNUBBER_START:
        return 0.0
    stroke = (abs(angle) - _SNUBBER_START) / (LIMIT - _SNUBBER_START)
    return -4.0 * min(stroke, 1.0) * speed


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
    world.find("body[@name='beam']").append(yoke)


def _stand(world):
    # The plinth and the support behind the rotating parts are fixed to the world.
    _part(world, "ink", (0, 0.1, 0.01), (0.18, 0.09, 0.01), name="base", contact=_SURFACE)
    _part(world, "slate", (0, 0.1, 0.018), (0.178, 0.088, 0.0021))
    _part(world, "steel", (0, 0.01, 0.006), (0.172, 0.0002, 0.0007))
    _part(world, "steel", (0, 0.148, 0.0225), (0.04, 0.04, 0.0025))
    _part(world, "ink", (0, 0.151, 0.18), (0.014, 0.013), kind="cylinder", euler=f"{pi / 2} 0 0")

    # The top of each compliant pad is tangent to the underside at the travel limit.
    for sign in (-1, 1):
        for y in (0.026, 0.174):
            x = sign * 0.163
            _part(world, "steel", (x, y, 0.0206), (0.005, 0.0006), kind="cylinder")
            _part(world, "ink", (x, y, 0.0213), (0.0031, 0.00055, 0.0001), euler="0 0 .7")
        x = sign * 0.164
        top = PIVOT[2] - abs(x) * tan(LIMIT) - 0.0075 / cos(LIMIT)
        z = top - 0.003 / cos(LIMIT)
        _part(world, "slate", (x, 0.1, z / 2), (0.010, z / 2), kind="cylinder")
        _part(world, "steel", (x, 0.1, 0.026), (0.017, 0.006), kind="cylinder")
        _part(world, "steel", (x, 0.1, z - 0.010), (0.0115, 0.004), kind="cylinder")
        _part(
            world,
            "rubber",
            (x, 0.1, z),
            (0.012, 0.016, 0.003),
            contact=_PAD,
            euler=f"0 {sign * LIMIT} 0",
            name="stop_left" if sign < 0 else "stop_right",
        )


def _dial(world, beam):
    # Fixed enamel face behind the beam. The needle pivots with the beam.
    _part(world, "slate", (0, 0.161, 0.235), (0.012, 0.010, 0.055))
    _part(world, "ink", (0, 0.156, 0.29), (0.056, 0.008, 0.029))
    _part(world, "brass", (0, 0.1475, 0.29), (0.053, 0.0006, 0.026))
    _part(world, "ceramic", (0, 0.1465, 0.29), (0.0515, 0.0006, 0.0245))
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
        (0.006, -0.038, "brass"),
    ):
        _part(beam, material, (0, y, 0), (radius, 0.001), kind="cylinder", euler=f"{pi / 2} 0 0")
    _part(beam, "steel", (0, 0.04, 0), (0.007, 0.013), kind="cylinder", euler=f"{pi / 2} 0 0")


def _deck(beam):
    _part(beam, "slate", (0, 0, 0), (0.3, 0.035, 0.0075), contact=_FRAME, name="bar")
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
        _part(beam, "steel", (side * 0.299, 0, 0), (0.001, 0.0351, 0.0076))
        for cm in range(1, 30):
            major = cm in (8, 16, 24)
            length = 0.014 if major else 0.007 if cm % 2 == 0 else 0.004
            x = side * cm / 100
            _part(
                beam,
                "brass" if major else "ceramic",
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
        range=_vec((-LIMIT, LIMIT)),
        damping=str(layout.damping),
        solreflimit=".004 1",
        solimplimit=".995 .999 .0005",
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
    _part(ref, "shell", (0, 0, 0), (HALF,) * 3, mass=layout.reference, name="reference")


def xml(layout):
    """Build the physical rig. The arm and grasp equalities are added by the controller."""
    root = ET.fromstring("""
    <mujoco model="Balance">
      <compiler angle="radian" autolimits="true"/>
      <option timestep=".002" gravity="0 0 -9.81" cone="elliptic" impratio="10"
              integrator="implicitfast" tolerance="1e-10"/>
      <visual>
        <global offwidth="1440" offheight="1440"/>
        <quality offsamples="4" shadowsize="4096"/>
        <map znear=".0025" shadowclip=".2"/>
        <headlight diffuse=".13 .13 .13" ambient=".34 .34 .36" specular=".10 .10 .10"/>
      </visual>
      <default>
        <geom friction=".95 .001 .00001" condim="4" solref=".004 1" solimp=".99 .999 .0004"/>
      </default>
      <asset/>
      <worldbody>
        <light type="directional" pos="-.42 -.61 1.15" dir=".37 .54 -1"
               diffuse=".42 .39 .34" specular=".31 .30 .25"/>
        <light type="directional" pos=".52 -.26 .87" dir="-.5 .3 -1"
               diffuse=".19 .21 .24" specular=".4 .4 .4" castshadow="false"/>
        <light type="directional" pos=".18 .5 .83" dir="-.18 -.64 -1"
               diffuse=".18 .18 .18" specular=".39 .38 .36" castshadow="false"/>
        <camera name="top" pos="0 -.75 .74" xyaxes="1 0 0 0 .6 .8"
                projection="orthographic" fovy=".68"/>
        <camera name="detail" pos=".39 -.99 .75"
                xyaxes=".94 .342 0 -.171 .47 .866" fovy="33"/>
        <geom type="plane" size="0 0 .01" name="table" contype="1" conaffinity="2"/>
        <geom type="box" pos="0 1 .48" size="2 .02 1.5" material="backdrop"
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
            shininess=".42",
        )
    world = root.find("worldbody")
    _stand(world)
    _balance(world, layout)
    _workshop(root)
    for i, (pos, mass) in enumerate(zip(HOME, layout.masses, strict=True)):
        cube = ET.SubElement(world, "body", name=f"cube{i}", pos=_vec(pos))
        ET.SubElement(cube, "freejoint", name=f"free{i}")
        _part(cube, "shell", (0, 0, 0), (HALF,) * 3, contact=_CUBE, name=f"cube{i}", mass=mass)
    return worktop(ET.tostring(root, encoding="unicode"))
