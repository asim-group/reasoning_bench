"""Outward-facing channels on the deep inserts of the Deflect tray."""

from xml.etree import ElementTree as ET

import numpy as np
from marble_maze.scene import _vec

# Local radial and tangential coordinates, then full lengths in millimetres.
BOXES = (
    ("back", -23.0, 0.0, 4.0, 46.0),
    ("left", -7.5, -21.0, 27.0, 4.0),
    ("right", -7.5, 21.0, 27.0, 4.0),
)


def guards(layout):
    """Yield the centre in mm and a right-handed local frame per deep seat."""
    if layout.shallow_pair is None:
        raise ValueError("Deflect requires the mixed-depth fixture")
    for i, point in enumerate(layout.pockets):
        if i not in layout.shallow_pair:
            p = np.array(point) * 1000
            n = p / np.linalg.norm(p)
            yield i, p, n, np.array([-n[1], n[0]])


def install(tray, layout):
    """Each fixed 2.8 g assembly contributes its own inertia to the carriage."""
    for i, p, n, _ in guards(layout):
        body = ET.SubElement(
            tray,
            "body",
            name=f"shield_{i}",
            pos=_vec([*(p * 0.001), 0]),
            euler=_vec([0, 0, np.arctan2(n[1], n[0])]),
        )
        for name, x, y, w, length in BOXES:
            ET.SubElement(
                body,
                "geom",
                name=f"guard_{i}_{name}",
                type="box",
                material="ink",
                pos=_vec([x * 0.001, y * 0.001, 0.005]),
                size=_vec([w * 0.0005, length * 0.0005, 0.005]),
                density="700",
                contype="1",
                conaffinity="2",
            )
