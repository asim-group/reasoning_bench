"""Concealed Spring Latch. The insertion depth is observable by probing the keeper."""

from xml.etree import ElementTree as ET

from .core import Design
from .mechanisms import _part, _spring_latch, _stroke, _xml

# The second triplet shifts each channel by one millimetre and changes order.
_DEPTH_MM = {128: 18, 129: 24, 130: 12, 131: 13, 132: 17, 133: 23}
DAMPED_SOURCES = {seed + 16: seed for seed in _DEPTH_MM}


def covered(seed, level):
    return level == 1 and type(seed) is int and (seed in _DEPTH_MM or seed in DAMPED_SOURCES)


def build(seed, level):
    if not covered(seed, level):
        raise ValueError("Covered Spring Latch requires level 1 and seeds 128–133 or 144–149")
    depth = _DEPTH_MM[DAMPED_SOURCES.get(seed, seed)]
    inner = ET.Element("body", name="internal_keepers")
    base = _spring_latch(None, level, fixed=(1, depth), inner=inner)
    root = ET.fromstring(base.world)
    if seed in DAMPED_SOURCES:
        # A 90 g plunger on a 340 N/m spring has critical damping of
        # 2 sqrt(m k) = 11.06 N s/m. Use a near-critical return and the
        # workbench contact response at the two compliant travel limits.
        root.find(".//joint[@name='spring_A']").attrib.update(
            damping="11", solreflimit=".004 1", solimplimit=".99 .999 .0004"
        )
    # The roof clears the ears by 1 mm at rest. The internal lips still
    # collide, but do not disclose the gap through shadows or reflections.
    for sign in (-1, 1):
        x = sign * 37
        _part(root, "slate", (x, 0, 72), (16, 66, 2))
        _part(root, "steel", (x, 0, 74.5), (15, 65, 0.5))
        for side in (-1, 1):
            _part(root, "steel", (x, side * 67, 41), (16, 1, 29))
            _part(root, "steel", (sign * 48, side * 9.5, 41), (5, 9.5, 29))
            _part(
                root, "brass", (sign * 45, side * 58, 75.2), (2, 0.2), shape="cylinder", visual=True
            )

    # Only the privileged reachability check receives the slot-center height.
    z = 94.5 - depth
    witness = _stroke((0, 0, 108), (0, 0, z, 660), (0, 40, z, 780))
    return Design(
        prompt=(
            "Seat the covered spring latch under the teal rear keeper. Press the rubber cap "
            "at (0, 0) mm, slide toward +Y and release with the carriage at 40 ± 4 mm. "
            "The 10 mm thick steel ears must enter a 16 mm high channel. Its center "
            "requires 11–25 mm of depression. The ears reach the lip after 9 mm of travel. "
            "Finish with the hand clear."
        ),
        world=_xml(root) + _xml(inner),
        skills={"approach": [witness[0]]},
        reference=["seat"],
        reference_skills={"seat": witness},
        observe=lambda data: {},
        grade=base.grade,
        budget=12,
        cameras={"top": {"pos": "0 0 .75", "xyaxes": "1 0 0 0 1 0", "fovy": "27"}},
        concealed_bodies=("internal_keepers",),
    )
