"""One calibration collision, then a different payload and one precision launch.

Even and odd seeds form counterfactual twins. Only friction and (above level 1)
the internal ballast assignment change. The controller never sets a puck pose,
velocity or external force. All four pucks slide freely on the same worktop.
"""

import xml.etree.ElementTree as ET
from dataclasses import replace
from math import cos, sin, tau
from random import Random

import mujoco as mj
import numpy as np

from .core import Design
from .pucks import _geom, _landed, _lane, _metres, _post, _relay_puck, _sweep, _xy

# Each entry holds sliding friction, front payload in grams and offline witness
# stroke durations for the four target marks. Only the private reachability
# witness uses these durations. Success depends entirely on measured motion.
_MARKS = (50, 55, 60, 65)
GLIDES = 128
_WITNESSES = {
    1: ((0.10, 50, (330, 320, 310, 300)), (0.18, 50, (250, 250, 240, 230))),
    2: ((0.10, 50, (350, 340, 320, 320)), (0.18, 75, (240, 230, 220, 220))),
    # The rear blue endpoints are nearly coincident here. The travel of the
    # rear amber striker helps separate wax drag from collision energy transfer.
    3: ((0.10, 50, (350, 340, 320, 320)), (0.127, 75, (290, 270, 270, 250))),
}


def _track(name, y, friction, grams, start, target, radius, *, transfer=False):
    track = _lane(y, target, radius, coverage=True, center_radius=0.8 if transfer else 3)
    track += _post(190, y, 3, 41, 31)
    # A 31 mm clearance under each acrylic cover admits the 24 mm pucks.
    if transfer:
        # Cover the full rear bumper. Print a narrow safety stripe along the
        # acrylic edge with registration marks over the fastening screws.
        track += _geom("guard", (82.5, y, 33), (104.5, 47, 2), solid=True)
        track += _geom("teal", (-21, y, 35.05), (1, 47, 0.05))
        for side in (-44, 44):
            for x in (-17, 182):
                track += _geom("steel", (x, y + side, 35.10), (2.3, 0.10))
                track += _geom("rubber", (x, y + side, 35.22), (1, 0.02))
    else:
        track += _geom("guard", (91, y, 33), (96, 47, 2), solid=True)
    track += _geom("red", (20, y, 0.39), (1.5, 40, 0.04))
    for color, x, mass in (("amber", -125, 80), ("blue", start, grams)):
        puck = ET.fromstring(_relay_puck(f"{name}_{color}", x, color, friction, mass / 1000))
        puck.set("pos", _metres((x, y, 12)))
        track += ET.tostring(puck, encoding="unicode")
    return track


def with_glides(design):
    """Recess each core by 1 mm and expose three fixed spherical sliding feet."""
    root = ET.fromstring(f"<scene>{design.world}</scene>")
    for puck in root.findall("body"):
        core = puck.find("geom")
        name = puck.get("name")
        mass = float(core.get("mass"))
        if mass <= 0 or puck.find("inertial") is not None:
            raise ValueError("Expected an unmodified relay puck")
        core.set("size", ".0188 .0115")
        core.set("pos", "0 0 .0005")
        # Compare contact shapes at equal total mass, COM and nominal inertia.
        # Like the bumper, the glides are part of the specified assembly mass.
        moment = mass * (3 * 0.0188**2 + 0.024**2) / 12
        ET.SubElement(
            puck,
            "inertial",
            pos="0 0 0",
            mass=str(mass),
            diaginertia=f"{moment} {moment} {mass * 0.0188**2 / 2}",
        )
        for i in range(3):
            angle = tau * i / 3
            x, y = 0.0168 * cos(angle), 0.0168 * sin(angle)
            ET.SubElement(
                puck,
                "geom",
                name=f"{name}_glide{i}",
                type="sphere",
                size=".0018",
                pos=f"{x:.11f} {y:.11f} -.0102",
                material="ivory",
                mass="0",
                contype="2",
                conaffinity="3",
                priority="2",
                friction=core.get("friction"),
            )
    return replace(
        design,
        world="".join(ET.tostring(item, encoding="unicode") for item in root),
        prompt=design.prompt + " Each puck slides on three fixed rounded feet.",
    )


def _stroke(y, ms, *, endpoint=-80.15):
    return _sweep((-184, y), (endpoint, y), lead=(-160.15, y), ms=ms)


def _calibrated(d):
    x = d.body("rear_blue").xpos[0] * 1000
    return 22 < x < 170 and _landed(d, "rear_blue", x, 62, 21)


def _impact_rule(model):
    """Track loaded contact pairs at integration frequency, independent of motor commands."""
    rear, front, forbidden = 1, 2, -1
    pairs = np.zeros((model.ngeom, model.ngeom), dtype=np.int8)
    arm = model.geom_contype == 16
    for lane, event in (("rear", rear), ("front", front)):
        amber = model.geom_bodyid == model.body(f"{lane}_amber").id
        blue = model.geom_bodyid == model.body(f"{lane}_blue").id
        pairs[np.ix_(amber, blue)] = event
        pairs[np.ix_(arm, blue)] = forbidden
    pairs += pairs.T
    force = np.zeros(6)
    stage = 0

    def check(d):
        nonlocal stage
        if stage == forbidden:
            return False
        previous = stage
        events = pairs[d.contact.geom[:, 0], d.contact.geom[:, 1]]
        for i in np.flatnonzero(events):
            event = events[i]
            if event == forbidden:
                stage = forbidden
                return False
            if event <= stage:
                continue
            mj.mj_contactForce(model, d, i, force)
            if force[0] <= 0:
                continue
            # Simultaneous events cannot count as a completed calibration.
            if event == front and (previous != rear or not _calibrated(d)):
                stage = forbidden
                return False
            stage = event
        return stage == front

    return check


def build(slug, seed, level, *, original_reference=False):
    if (
        slug != "blind-brake"
        or type(seed) is not int
        or type(level) is not int
        or level not in _WITNESSES
    ):
        raise ValueError("Invalid task, seed or level")
    if GLIDES <= seed < GLIDES + 16:
        base = build(slug, seed - GLIDES, level, original_reference=original_reference)
        return with_glides(base)
    transfer = level == 3 and seed >= 8
    endpoint = -80.15
    if transfer:
        from .brake_transfer import config, reference_endpoint

        target, friction, front_g, duration = config(seed)
        if not original_reference:
            endpoint = reference_endpoint(seed)
    else:
        pair, parity = divmod(seed, 2)
        index = pair % len(_MARKS)
        target = _MARKS[index]
        variant = parity ^ Random(f"brake-{level}-{pair}").randrange(2)
        friction, front_g, times = _WITNESSES[level][variant]
        duration = times[index]
    radius = (8, 6, 4.5)[level - 1]
    world = _track("rear", 62, friction, 125 - front_g, 6, None, radius, transfer=transfer)
    world += _track(
        "front", -62, friction, front_g, 6 if level == 1 else 20, target, radius, transfer=transfer
    )
    loads = (
        "The rear blue is 75 g and the front blue is 50 g."
        if level == 1
        else ("One blue is 50 g and the other 75 g. Their ballast is hidden.")
    )
    prompt = (
        "Calibrate on the rear lane (+62 mm) by sending its blue center past x=22 mm. "
        f"Land the front blue center within {radius} mm of ({target}, -62) mm. "
        "Both 80 g amber centers must stop before the red lines at x=20 mm. "
        "Leave all four pucks upright and stationary in their lanes. "
        f"{loads} Both lanes share an unknown sliding friction between 0.10 and 0.18. "
        "Clear covers block direct access to the blue pucks. "
        "If using the joint templates, send the six probe vectors first, observe both "
        "rear stopping positions, then adapt the six launch vectors. In each path, "
        "vector 5 drives the same 80 mm eastward stroke. Replace its last number in "
        "launch with your chosen duration in ms (10 ms increments, shorter is faster). "
        "The 460 ms launch template is deliberately slow."
    )

    def observe(d):
        return {
            **{
                f"{name}_mm": _xy(d, name)
                for name in ("rear_amber", "rear_blue", "front_amber", "front_blue")
            },
            "target_mm": [target, -62],
            "radius_mm": radius,
        }

    def grade(d):
        for lane, y in (("rear", 62), ("front", -62)):
            name = f"{lane}_amber"
            x = d.body(name).xpos[0] * 1000
            if not (-185 < x < 20 and _landed(d, name, x, y, 21)):
                return False
        return _calibrated(d) and _landed(d, "front_blue", target, -62, radius)

    return Design(
        prompt,
        world,
        {"probe": _stroke(62, 270), "launch": _stroke(-62, 460)},
        ["probe", "launch"],
        observe,
        grade,
        2,
        assets='<material name="guard" rgba=".55 .84 .95 .19" specular=".82"/>',
        # The 70 mm group has the fastest strikes. Halve the step for every
        # member of that group, including repeats, to resolve bumper contact.
        substeps=8 if transfer and target == 70 and not original_reference else 4,
        reference_skills={
            "probe": _stroke(62, 270),
            "launch": _stroke(-62, duration, endpoint=endpoint),
        },
        contact_rule=_impact_rule,
    )
