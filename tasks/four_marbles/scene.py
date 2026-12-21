"""An open deck with four recessed seats and four independently rolling balls."""

from math import atan, cos, hypot, sin, tau
from xml.etree import ElementTree as ET

from marble_maze.scene import RADIUS, WALL, _frame, _geom, _handles, _vec, perimeter, tray_scene

from .layout import WIDE_HALF_WIDTH

HALF_WIDTH = 0.009
EDGE = 0.108 + WALL / 2


def _seat(tray, index, x, y, depth, h):
    # The upper envelopes of four sloping plates form an inverted pyramid.
    # Their outer edges meet the flat deck at z=0. No forces or joints retain a ball.
    angle = atan(depth / h)
    thickness = 0.001
    offset = h / 2 + sin(angle) * thickness
    length = hypot(h, depth) / 2
    z = -depth / 2 - cos(angle) * thickness
    for side in (-1, 1):
        for axis in (0, 1):
            a = side * angle
            _geom(
                tray,
                "box",
                (x + (1 - axis) * side * offset, y + axis * side * offset, z),
                (length, h, thickness) if axis == 0 else (h, length, thickness),
                "teal",
                solid=True,
                name=f"socket_{index}_{axis}_{side}",
                euler=_vec((axis * a, -(1 - axis) * a, 0)),
                friction=".45 .00005 .00006",
            )
    for name in ("ink", "brass"):
        ET.SubElement(
            tray,
            "geom",
            type="mesh",
            mesh=f"rim_{name}",
            material=name,
            pos=_vec((x, y, 0)),
            contype="0",
            conaffinity="0",
            mass="0",
        )


def _rim(asset, name, inner, outer, height):
    """Turn a thin, non-colliding circular bezel around each four-facet socket."""
    profile = ((outer, -0.00015), (outer, height), (inner, height), (inner, -0.00015))
    vertices, faces = [], []
    segments = 48
    for i in range(segments):
        theta = tau * i / segments
        for j, (r, z) in enumerate(profile):
            vertices.extend((r * cos(theta), r * sin(theta), z))
            current, following = 4 * i, 4 * ((i + 1) % segments)
            k = (j + 1) % 4
            faces.extend(
                (current + j, following + j, following + k, current + j, following + k, current + k)
            )
    ET.SubElement(asset, "mesh", name=f"rim_{name}", vertex=_vec(vertices), face=_vec(faces))


def _deck(tray, pockets, depths, h):
    # A full central slab and two strips with square openings for the sloped seats.
    # Keep the original decomposition on the corner fixture. The pinwheel
    # has seats close to the midline, so its two outer strips extend inward.
    middle = 0.075 if min(abs(x) for x, _ in pockets) > 0.084 else 0.012
    slabs = [(-middle, middle, -EDGE, EDGE)]
    for side in (-1, 1):
        left, right = sorted((side * middle, side * EDGE))
        bottom = -EDGE
        for y, x in sorted((y, x) for x, y in pockets if side * x > 0):
            slabs.extend(
                [
                    (left, right, bottom, y - h),
                    (left, x - h, y - h, y + h),
                    (x + h, right, y - h, y + h),
                ]
            )
            bottom = y + h
        slabs.append((left, right, bottom, EDGE))
    for i, (x0, x1, y0, y1) in enumerate(slabs):
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Seat openings must be disjoint and inside their deck strips")
        _geom(
            tray,
            "box",
            ((x0 + x1) / 2, (y0 + y1) / 2, -0.004),
            ((x1 - x0) / 2, (y1 - y0) / 2, 0.004),
            "deck",
            solid=True,
            name=f"deck_{i}",
        )
    for i, (x, y) in enumerate(pockets):
        _seat(tray, i, x, y, depths[i], h)


def xml(layout, occlusion="none"):
    if occlusion != "none":
        raise ValueError("Four Marbles uses a fully visible tray")
    root, world, tray = tray_scene()
    root.set("model", "Four Marbles")
    h = WIDE_HALF_WIDTH if layout.shallow_pair else HALF_WIDTH
    scale = h / HALF_WIDTH
    _rim(root.find("asset"), "ink", 0.00865 * scale, 0.01285 * scale, 0.00008)
    _rim(root.find("asset"), "brass", 0.0105 * scale, 0.0113 * scale, 0.00016)
    _deck(tray, layout.pockets, layout.depths(), h)
    for i, (pos, size) in enumerate(perimeter()):
        _geom(tray, "box", pos, size, "ink", solid=True, name=f"wall_{i}")
    _frame(tray)
    _handles(tray)
    if layout.guarded:
        from .guards import install

        install(tray, layout)
    for i, (x, y) in enumerate(layout.marbles):
        ball = ET.SubElement(world, "body", name=f"ball_{i}", pos=_vec((x, y, RADIUS)))
        ET.SubElement(ball, "freejoint", name=f"marble_{i}")
        ET.SubElement(
            ball,
            "geom",
            name=f"marble_{i}",
            type="sphere",
            size=str(RADIUS),
            mass=".003",
            material="enamel",
            contype="2",
            conaffinity="3",
        )
    return ET.tostring(root, encoding="unicode")
