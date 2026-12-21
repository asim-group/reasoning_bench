"""One-way, spring-return gate for the final full-width Runoff passage."""

from copy import deepcopy
from xml.etree import ElementTree as ET


def _cut_grooves(tray, north):
    """Cut two through-slots 7 mm ahead of the vane, with a solid 12 mm bridge.

    At 2.6 mm wide, a slot seats a stationary 12 mm sphere about 0.14 mm
    below the deck. A rolling ball can carry enough momentum to climb out.
    Work in integer micrometres so adjoining boxes meet at identical edges.
    """

    def axes(u, v):
        return (u, v) if north else (v, u)

    def plane(values):
        return axes(*(round(float(x) * 1_000_000) for x in values.split()[:2]))

    for slab in tray.findall("geom"):
        name = slab.get("name", "")
        if not name.startswith("deck_"):
            continue
        x, y = plane(slab.get("pos"))
        w, h = plane(slab.get("size"))
        left, right, bottom, top = x - w, x + w, y - h, y + h
        low, high = max(bottom, 63700), min(top, 66300)
        if low >= high or right <= 72000 or (left >= 84000 and right <= 96000):
            continue
        # Preserve the surrounding deck, even on slabs spanning the whole
        # board. Stop new seams at the entrance rail of the final corridor.
        pieces = [
            (left, bottom, min(right, 72000), top),
            (max(left, 72000), bottom, right, low),
            (max(left, 72000), high, right, top),
            (max(left, 84000), low, min(right, 96000), high),
        ]
        tray.remove(slab)
        for i, (a, b, c, d) in enumerate(pieces):
            if a >= c or b >= d:
                continue
            u, v = axes(a + c, b + d)
            du, dv = axes(c - a, d - b)
            piece = deepcopy(slab)
            piece.set("name", f"{name}_{i}")
            piece.set("pos", f"{u / 2e6} {v / 2e6} -.004")
            piece.set("size", f"{du / 2e6} {dv / 2e6} .004")
            tray.append(piece)


def add_gate(root, direction, *, approach=(5, 4), grooves=False):
    """Attach the gate to the free tray. Positive direction allows positive yaw.

    The approach is the cell immediately preceding the goal. The 16 mm vane
    leaves 8.5 mm on each side inside the 33 mm corridor. A 12 mm ball must
    physically turn the vane to clear the gate. The hidden stop has 15 mrad
    of backlash, so slight motion of the tray alone need not reveal its side.
    """
    if isinstance(direction, bool) or direction not in (-1, 1):
        raise ValueError("Turnstile direction must be -1 or +1")
    if approach not in ((5, 4), (4, 5)):
        raise ValueError("Turnstile approach must be a neighbor of the goal")
    tray = root.find(".//body[@name='carriage']")
    if tray is None:
        raise ValueError("Turnstile requires the tray carriage")

    north = approach == (5, 4)
    if grooves:
        _cut_grooves(tray, north)
    turn = ET.SubElement(
        tray, "body", name="turnstile", pos=".090 .072 .0063" if north else ".072 .090 .0063"
    )
    ET.SubElement(
        turn,
        "joint",
        name="check",
        type="hinge",
        axis="0 0 1",
        limited="true",
        range="-0.015 1.53" if direction == 1 else "-1.53 0.015",
        stiffness="1.5e-6",
        damping="1.5e-7",
        solreflimit=".003 1",
        solimplimit=".98 .999 .001",
    )
    # The 0.9 g vane supplies the complete moving inertia. The pin is a
    # visual marker for its axis. It lies inside the vane at ball height.
    ET.SubElement(
        turn,
        "geom",
        name="vane",
        type="box",
        size=".008 .0009 .0055" if north else ".0009 .008 .0055",
        rgba=".64 .23 .93 1",
        mass=".0009",
        contype="1",
        conaffinity="2",
    )
    ET.SubElement(
        turn,
        "geom",
        name="pivot",
        type="cylinder",
        size=".00084 .0063",
        material="steel",
        mass="0",
        contype="0",
        conaffinity="0",
    )
