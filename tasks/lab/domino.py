"""Opt-in Domino Fork contact materials, sweep clearance and inspection view."""

from copy import deepcopy
from xml.etree import ElementTree as ET

from .pucks import _sweep

PROFILE = "impact-v1"


def validate(profile, task):
    if profile != PROFILE or task != "domino-fork":
        raise ValueError(f"--domino-profile {PROFILE} requires domino-fork")


def configure(design):
    """Apply the impact profile to a fresh Domino Fork design."""
    world = ET.fromstring(f"<worldbody>{design.world}</worldbody>")
    for body in world.findall("body"):
        tile = body.find("geom[@contype='2']")
        if tile is None or tile.get("type") != "box":
            raise ValueError("Expected one solid box per domino")
        # MuJoCo tests each type against the other geometry's affinity.
        # The visible tile accepts the table (1) and other tiles (4).
        # Its massless copy accepts only the arm (16). Neither box accepts
        # the other, so no pair receives two sets of constraints.
        hand_contact = deepcopy(tile)
        tile.attrib.update(contype="4", conaffinity="5", solref=".001 1")
        hand_contact.attrib.pop("material")
        hand_contact.attrib.update(
            contype="8",
            conaffinity="16",
            solref=".004 1",
            mass="0",
            group="3",
            rgba="0 0 0 0",
        )
        body.append(hand_contact)
    design.world = "".join(ET.tostring(node, encoding="unicode") for node in world)
    design.substeps = 4
    # Both slides share one gripper drive. Use the existing Panda mimic
    # constraint and the same 4 ms limit response as the fingertips.
    design.coupled_jaws = True

    # Clear the first tile as it falls, keeping the original timing on both branches.
    for name, path in design.skills.items():
        x, y = path[0][:2]
        travel = 31 if path[2][0] > x else -31
        design.skills[name] = _sweep((x, y), (x + travel, y), ms=path[2][-1], z=27)

    # Look under the palm toward a point 51 mm above the table center.
    design.cameras = {
        "detail": {
            "pos": "0 -0.72 0.46",
            "xyaxes": "1 0 -0 0 0.4939264123 0.8695037086",
            "fovy": "29",
        }
    }
