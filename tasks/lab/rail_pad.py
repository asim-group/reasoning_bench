"""Optional solid finger pad for newly versioned Panda rail fixtures."""

from xml.etree import ElementTree as ET

# Symmetric inscribed footprint of finger_graphite.stl near the URDF contact plane.
# Convex support for a flat rail grip, approximating the tread grooves as filled.
FOOTPRINT_MM = (
    (-8.70, 36.30),
    (8.70, 36.30),
    (8.70, 49.80),
    (7.60, 51.60),
    (5.00, 53.45),
    (-5.00, 53.45),
    (-7.60, 51.60),
    (-8.70, 49.80),
)


def fit_rail_pads(root):
    """Call after add_arm(root, PANDA) before computing the MJCF scene digest."""
    vertices = " ".join(
        f"{v * 0.001:.9f}"
        for y in (-7.60, 7.60)
        for x, z in FOOTPRINT_MM
        for v in (x, y, z - 45.25)
    )
    pads = [root.find(f".//geom[@name='pad_{s}']") for s in ("left", "right")]
    for pad, sign in zip(pads, (1, -1), strict=True):
        if (
            pad is None
            or pad.get("type") != "box"
            or tuple(map(float, pad.get("size", "").split())) != (0.00875, 0.0076, 0.00925)
            or tuple(map(float, pad.get("pos", "").split())) != (0, sign * 0.00758, 0.04525)
            or pad.get("group") != "3"
        ):
            raise ValueError("Expected the stock Panda URDF rubber pads")
    ET.SubElement(root.find("asset"), "mesh", name="rail_pad_hull", vertex=vertices)
    for pad in pads:
        del pad.attrib["size"]
        pad.set("type", "mesh")
        pad.set("mesh", "rail_pad_hull")
