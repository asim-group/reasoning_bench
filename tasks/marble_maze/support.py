"""Optional load-bearing contacts for the direct SO-101 fixture.

Two existing stand rails meet the underside of the rigid tray's perimeter at
z = -8 mm. Their 7 mm lateral overlap is independent of the maze cutouts.
A compliant interface represents a thin grippy lining. Friction and numerical
compliance are benchmark assumptions, not measurements on a hardware rig.
The stand supplies no tension. Lifting the tray opens the contacts naturally.
"""

from functools import partial
from xml.etree import ElementTree as ET

from .bimanual import SIDES, scene
from .scene import xml
from .servo import ServoTrial


def _bearing(parent, name, position, size, mask, affinity):
    """Reuse a visible box. Fail if the underlying fixture has changed shape."""
    matches = [
        geom
        for geom in parent.findall("geom")
        if geom.get("type") == "box"
        and tuple(map(float, geom.get("pos", "").split())) == position
        and tuple(map(float, geom.get("size", "").split())) == size
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected a single {name} box at {position}")
    # Bits 1 and 2 remain exclusive to the existing ball and maze collisions.
    # Three contact directions provide friction without torsional restraints.
    matches[0].attrib.update(
        name=name,
        contype=str(mask),
        conaffinity=str(affinity),
        condim="3",
        friction=".60 .00001 .00001",
        solref=".008 1",
        solimp=".70 .95 .001",
    )


def _contacts(layout, *, occlusion, base):
    root = ET.fromstring(base(layout, occlusion=occlusion))
    world = root.find("worldbody")
    tray = world.find("body[@name='carriage']")
    for side, sign in zip(SIDES, (1, -1), strict=True):
        _bearing(
            world,
            f"support_{side}",
            (sign * 0.1115, 0, -0.013),
            (0.005, 0.112, 0.005),
            4,
            8,
        )
        _bearing(
            tray,
            f"sill_{side}",
            (sign * 0.1135, 0, -0.0055),
            (0.004, 0.1175, 0.0025),
            8,
            4,
        )
    return ET.tostring(root, encoding="unicode")


class ContactStandTrial(ServoTrial):
    """Retain the servo protocol, limits and grip welds with a freely supported tray."""

    @staticmethod
    def _scene(layout, spec, *, occlusion="none", build_xml=xml):
        source, model = scene(
            layout,
            spec,
            occlusion=occlusion,
            build_xml=partial(_contacts, base=build_xml),
        )
        # The shared trial expects the named equality to exist. Disable it in
        # both the hashed source and the compiled defaults before any MjData
        # is created for the trial. A reset also starts without a stand weld.
        root = ET.fromstring(source)
        root.find("equality/weld[@name='stand']").set("active", "false")
        model.eq_active0[model.equality("stand").id] = False
        return ET.tostring(root, encoding="unicode"), model
