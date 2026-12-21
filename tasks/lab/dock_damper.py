"""Concealed rotary damper with angular free play for Pendulum Dock.

The shaft turns freely inside the rotor's drive slot until it meets
one of the two ends. A limited fixed tendon represents the two-sided
constraint on relative angle. MuJoCo integrates the rotor and dissipates
energy through its hinge damping, including on changes of direction.
"""

from math import radians
from xml.etree import ElementTree as ET

PAIR = (96, 97)
FAST_PAIR = (98, 99)
FAST_LIMIT_MS = 1720
PLAY_DEG = 8.5
DRAG = {96: 0.00016, 97: 0.0016}  # N m s/rad


def condition(seed):
    if seed in FAST_PAIR:
        return "fast-free-play"
    if seed in PAIR:
        return "free-play"
    return None


def layout(seed):
    """The target and fractional insert depth match across the two dampers."""
    if not condition(seed):
        raise ValueError("Unknown Pendulum Dock damper")
    return 85, 66.45


def attach(design, seed):
    """Equip a fresh Pendulum Dock design with the damper and its private witness."""
    goal, _ = layout(seed)
    fast = seed in FAST_PAIR
    if fast:
        seed = PAIR[FAST_PAIR.index(seed)]
    root = ET.fromstring(f"<world>{design.world}</world>")
    cart = root.find(".//body[@name='cart']")
    # The 6 g disc is inside the 24 mm high carriage. Deduct its mass
    # from the stationary shell so the translating mass stays at 260 g.
    cart.find("geom[@name='carriage']").set("mass", ".184")
    cart.append(
        ET.fromstring(f"""
        <body name="damper" pos="0 -.015 0">
          <joint name="rotor" type="hinge" axis="0 1 0" damping="{DRAG[seed]}"/>
          <geom name="rotor_disc" type="cylinder" size=".009 .002"
                euler="1.570796327 0 0" mass=".006" material="catch_rail"
                contype="0" conaffinity="0"/>
        </body>""")
    )
    design.world = "".join(ET.tostring(child, encoding="unicode") for child in root)
    limit = radians(PLAY_DEG)
    design.tendons = f"""
        <fixed name="drive_lugs" limited="true" range="{-limit:.12g} {limit:.12g}"
               solreflimit=".003 1" solimplimit=".995 .999 .0005">
          <joint joint="swing" coef="1"/>
          <joint joint="rotor" coef="-1"/>
        </fixed>"""
    design.prompt += (
        " A concealed rotary damper has unknown resistance. The shaft has"
        f" {PLAY_DEG} degrees of free play in either direction relative to the rotor."
    )
    x, travel, brake = (55.0242, 160, 370) if seed == PAIR[0] else (52.3687, 220, 260)
    design.reference_skills["transport"] = [
        *design.reference_skills["transport"][:3],
        (-10, 150, 143, 24, 380),
        (x, 150, 143, 24, travel),
        (goal, 150, 143, 24, brake),
        (goal, 150, 203, 54, 240),
    ]
    if fast:
        path = design.reference_skills["transport"]
        path[1] = (-100, 150, 143, 28.5, 260)
        path[-1] = (goal, 150, 170, 48, 110)
    return design
