"""A two-axis workshop scale with a pitch cradle and a rolling deck."""

from math import pi, radians
from random import Random
from xml.etree import ElementTree as ET

from balance import scene

END = {"pos": ".78 .10 .18", "xyaxes": "0 1 0 0 0 1", "fovy": "26"}
AXES = ((7, 0), (-7, 0), (0, 7), (0, -7))
MOUNTS = ("-.012 -.66 .838", ".012 -.66 .862")
PLANAR_START = 144
MOUNT_SIZE = 64


def mount(seed):
    """Every new batch of loads is crossed with the same two independent mounts."""
    return MOUNTS[((seed - PLANAR_START) // MOUNT_SIZE) % len(MOUNTS)]


def planar(seed, marks):
    """Cross two masses with a rectangle of eccentric loads and repeat on both mounts."""
    if seed < PLANAR_START:
        raise ValueError("Planar seeds start at 144")
    batch, index = divmod(seed - PLANAR_START, len(MOUNTS) * MOUNT_SIZE)
    group, case = divmod(index % MOUNT_SIZE, 8)
    rng = Random(f"planar:{batch * len(marks) + group}")
    # Each axis has its own two magnitudes. Twins can differ in just X or just Y.
    xs = [-rng.randint(150, 600) / 100, rng.randint(150, 600) / 100]
    ys = [-rng.randint(150, 600) / 100, rng.randint(150, 600) / 100]
    cases = [(mass, (x, y)) for mass in (120, 200) for x in xs for y in ys]
    rng.shuffle(cases)
    return marks[group], *cases[case]


def score(rows):
    """Score only complete mass-by-direction groups, including incomplete groups as misses."""
    seeds = {row["seed"] for row in rows}
    passed = {row["seed"] for row in rows if row["success"]}
    groups = {seed // 8 for seed in seeds}
    if len(seeds) != len(rows):
        raise ValueError("Duplicate Gimbal seed")
    solved = sum(passed.issuperset(range(i * 8, (i + 1) * 8)) for i in groups)
    return {
        "metric": "all_eight_loads_percent",
        "gimbal_groups": len(groups),
        "groups_solved": solved,
        "missing": 8 * len(groups) - len(seeds),
        "score": round(100 * solved / len(groups), 4),
    }


def load(seed, marks):
    """Cross the same four internal weight placements with both cube masses."""
    i, case = divmod(seed - 80, 8)
    if not 0 <= i < len(marks):
        raise ValueError("Gimbal seeds run from 80 to 143")
    cases = [(mass, shift) for mass in (120, 200) for shift in AXES]
    Random(f"gimbal:{i}").shuffle(cases)
    return marks[i], *cases[case]


def fit(world, beam):
    # The pointer and rear shaft follow pitch only. A second bearing, fixed
    # in the cradle, lets the deck and pendulum roll around the long axis.
    cradle = ET.Element("body", name="cradle", pos=beam.get("pos"))
    world.insert(list(world).index(beam), cradle)
    world.remove(beam)
    beam.set("pos", "0 0 0")
    pivot = beam.find("joint[@name='pivot']")
    beam.remove(pivot)
    cradle.append(pivot)
    ET.SubElement(cradle, "inertial", mass=".055", pos="0 0 0", diaginertia="3.3e-5 5.2e-6 3.3e-5")
    for part in beam.findall("geom"):
        if part.get("material") == "warning":
            x, _, z = part.get("pos").split()
            part.set("pos", f"{x} .041 {z}")
        elif part.get("pos") == "0 0.04 0":
            # A recessed transverse pin clears the rolling mat and cheeks.
            part.attrib.update(name="cradle_pin", pos="0 .037 0", size=".0032 .004")
        else:
            continue
        beam.remove(part)
        cradle.append(part)
    scene._part(
        cradle,
        "brass",
        (0, 0.037, 0),
        (0.006, 0.0008),
        kind="cylinder",
        euler=f"{pi / 2} 0 0",
        name="cradle_collar",
        contact=(0, 18),
    )
    cradle.append(beam)
    ET.SubElement(
        beam,
        "joint",
        name="roll",
        axis="1 0 0",
        type="hinge",
        damping=".03",
        range=f"{-radians(5)} {radians(5)}",
        solreflimit=".004 1",
        solimplimit=".99 .999 .0004",
    )
    # A flush end stripe is aligned with the deck, never with the image.
    scene._part(beam, "ink", (0.3001, 0, 0), (0.0001, 0.034, 0.007), name="roll_face")
    scene._part(beam, "steel", (0.30022, 0, 0), (0.00002, 0.03035, 0.00185), name="roll_rim")
    scene._part(beam, "teal", (0.30027, 0, 0), (0.00003, 0.030, 0.0015), name="roll_stripe")
    for sign in (-1, 1):
        scene._part(
            beam,
            "steel",
            (0.29985, sign * 0.03225, 0),
            (0.00155, 0.00055),
            name=f"end_screw_{sign}",
            kind="cylinder",
            euler=f"0 {pi / 2} 0",
        )
    ET.SubElement(world, "camera", name="end", **END)
