"""Two concealed keeper channels in series on the damped Spring Latch."""

from dataclasses import replace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import keeper
from .mechanisms import _part, _stroke, _xml

# Full factorial within each quartet, with reordered depths on the transfer set.
_DEPTHS_MM = {
    160: (13, 13),
    161: (13, 23),
    162: (23, 13),
    163: (23, 23),
    164: (24, 12),
    165: (12, 24),
    166: (24, 24),
    167: (12, 12),
}
BAR_SOURCES = {seed + 8: seed for seed in _DEPTHS_MM}
CHEEK_SOURCES = {seed + 16: seed for seed in _DEPTHS_MM}
SOURCES = {**{seed: seed for seed in _DEPTHS_MM}, **BAR_SOURCES, **CHEEK_SOURCES}
PROMPT = (
    "Seat the spring latch under the second of two covered rear keepers. "
    "Press the rubber cap at (0, 0) mm and slide toward +Y. Each 16 mm channel "
    "independently requires 12–24 mm depression at its center. The steel ears "
    "are 10 mm thick and extend 10 mm forward and back. They enter the first "
    "channel at 9 mm of travel and clear it at 31 mm. Adjust depth in the gap "
    "before the second channel at 36 mm. Release at 40 ± 4 mm of travel. "
    "Leave both ears seated against the second ceiling with the hand clear."
)


def covered(seed, level):
    return level == 1 and type(seed) is int and seed in SOURCES


def _channel(inner, name, start, end, depth, opening_mm):
    # The ear center starts at z=64 mm. Fill all the way to the cover and
    # base so an uncompressed ear cannot skate over a low channel.
    center = 64 - depth
    for side, x in (("left", -34), ("right", 34)):
        for face, color, low, high in (
            ("floor", "steel", 12, center - opening_mm / 2),
            ("ceiling", "teal", center + opening_mm / 2, 70),
        ):
            _part(
                inner,
                color,
                (x, (start + end) / 2, (low + high) / 2),
                (9, (end - start) / 2, (high - low) / 2),
                name=f"{name}_{side}_{face}",
            )


def ceiling_loads(data):
    """Normal forces supporting the spring under each final ceiling, in N."""
    m = data.model
    ear = m.geom("latch_ear").id
    sides = {m.geom(f"second_{side}_ceiling").id: i for i, side in enumerate(("left", "right"))}
    loads = np.zeros(2)
    force = np.empty(6)
    for k, contact in enumerate(data.contact):
        a, b = contact.geom
        # Positive Z from ear toward the underside excludes edge jams.
        normal_z = contact.frame[2]
        if b == ear:
            a, b, normal_z = b, a, -normal_z
        if a == ear and b in sides and normal_z > 0.99:
            mj.mj_contactForce(m, data, k, force)
            loads[sides[b]] += force[0]
    return loads


def build(seed, level):
    if not covered(seed, level):
        raise ValueError("Two-stage Spring Latch requires level 1 and seeds 160–183")
    return _fixture(
        *_DEPTHS_MM[SOURCES[seed]],
        opening_mm=16,
        prompt=PROMPT,
        bar=seed in BAR_SOURCES,
        cheeks=seed in CHEEK_SOURCES,
    )


def _fixture(first, second, *, opening_mm, prompt, bar=False, cheeks=False):
    """Same plunger and release rule for the standard and precision channels."""
    base = keeper.build(144, 1)
    root = ET.fromstring(f"<world>{base.world}</world>")
    root.find(".//body[@name='spring_A']/geom[@pos='0 0 0']").set("name", "latch_ear")
    inner = root.find("body[@name='internal_keepers']")
    for lip in list(inner):
        if float(lip.get("pos").split()[1]) > 0:
            inner.remove(lip)
    _channel(inner, "first", 19, 21, first, opening_mm)
    _channel(inner, "second", 46, 65, second, opening_mm)

    if bar:
        # A fixed bridge between the two guard plates closes the front of
        # the slot. The moving cap starts at Y = -14 mm, leaving 1 mm clearance.
        _part(
            root.find("body[@name='fixture']"),
            "steel",
            (0, -17.5, 70),
            (21, 2.5, 5),
            name="nose_bar",
        )
        prompt += (
            " A fixed steel bar crosses the slot in front of the cap at "
            "Y = −20 to −15 mm, Z = 65 to 75 mm."
        )
    elif cheeks:
        # Redistribute 2 g of the cap into two guide cheeks. Both are part
        # of the same rigid plunger, preserving the 90 g mass and preload.
        plunger = root.find(".//body[@name='spring_A']")
        plunger.find("geom[@material='amber']").set("mass", "0.021")
        for side, y in (("front", -15), ("rear", 15)):
            _part(plunger, "amber", (0, y, 22), (20, 1, 7), mass=1, name=f"cheek_{side}")
        prompt += (
            " Two raised cheeks move with the cap. They extend 8 mm above its rubber "
            "surface and leave 28 mm clear along Y."
        )

    # The 10 mm thick ear rises by half the spare height at release.
    # The runner checks this predicate continuously over the final 250 ms.
    return_mm = (opening_mm - 10) / 2

    def grade(data):
        track, spring = data.joint("track_A"), data.joint("spring_A")
        return bool(
            abs(track.qpos[0] * 1000 - 40) <= 4
            and abs(spring.qpos[0] * 1000 + second - return_mm) <= 1
            and max(abs(track.qvel[0]), abs(spring.qvel[0])) < 0.01
            and min(ceiling_loads(data)) > 0.5
        )

    # The closed pads extend 9.5 mm below the tip. Only the private witness
    # has access to the channel depths. The public skill remains a high approach.
    z1, z2 = 94.5 - first, 94.5 - second
    witness = _stroke(
        (0, 0, 108),
        (0, 0, z1, 660),
        (0, 33, z1, 780),
        (0, 33, z2, 500),
        (0, 40, z2, 510),
    )
    return replace(
        base,
        prompt=prompt,
        world="".join(_xml(body) for body in root),
        grade=grade,
        budget=20,
        reference_skills={"seat": witness},
    )
