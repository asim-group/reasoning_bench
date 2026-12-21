"""Sort a concealed pair of mechanical depth gauges by feel."""

from dataclasses import replace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import keeper
from .mechanisms import _part, _stroke, _xml

# Diagonal matches and a directed three-cycle. Each individual stop occurs
# exactly once with each answer. Reverse the cycle on the transfer fixture.
_PAIRS_MM = (
    (16, 16),
    (16, 19.5),
    (19.5, 19.5),
    (23, 16),
    (19.5, 23),
    (23, 23),
    (19.7, 16.3),
    (22.8, 23.4),
    (15.8, 23.4),
    (19.7, 19.2),
    (15.8, 16.3),
    (22.8, 19.2),
)
PROMPT = (
    "Compare the two concealed depth gauges and latch the carriage in the matching bin. "
    "Slide the rubber cap from (0,0) mm along Y. At Y = -10 and +10 mm, separate "
    "steel stops limit the downward stroke to 15–24 mm. The difference in stroke "
    "is either ≤1 mm (route to +Y) or ≥3 mm (route to -Y). "
    "Both gauges can be sampled before committing. Each bin entrance starts at "
    "16 mm of travel and admits 10–13 mm depression until 39 mm of travel. "
    "Reaching 30 mm toward the wrong bin ends the trial. Release at 42 ± 3 mm toward the correct bin "
    "to catch both ears under the roof for 250 ms with the hand clear. You have 20 commands."
)


def covered(seed, level):
    return level == 1 and type(seed) is int and 224 <= seed < 224 + len(_PAIRS_MM)


def _block(inner, name, x, y0, y1, lo, hi):
    _part(
        inner,
        "steel",
        (x, (y0 + y1) / 2, (lo + hi) / 2),
        (9, abs(y1 - y0) / 2, (hi - lo) / 2),
        name=name,
    )


def roof_loads(data, end):
    """Force on each ear from the underside of the selected pocket roof."""
    m = data.model
    ear = m.geom("latch_ear").id
    roofs = {m.geom(f"{end}_{side}_roof").id: i for i, side in enumerate(("left", "right"))}
    loads = np.zeros(2)
    force = np.empty(6)
    for k, contact in enumerate(data.contact):
        a, b = contact.geom
        nz = contact.frame[2]
        if b == ear:
            a, b, nz = b, a, -nz
        if a == ear and b in roofs and nz > 0.99:
            mj.mj_contactForce(m, data, k, force)
            loads[roofs[b]] += force[0]
    return loads


def build(seed, level):
    if not covered(seed, level):
        raise ValueError("Gauge comparator requires level 1 and seeds 224–235")
    front, rear = _PAIRS_MM[seed - 224]
    direction = 1 if abs(front - rear) <= 1 else -1
    end = "rear" if direction == 1 else "front"
    base = keeper.build(144, 1)
    root = ET.fromstring(f"<world>{base.world}</world>")
    root.find(".//body[@name='spring_A']/geom[@pos='0 0 0']").set("name", "latch_ear")
    inner = root.find("body[@name='internal_keepers']")
    inner.clear()
    inner.set("name", "internal_keepers")
    # At rest the ear occupies Z=59..69 and Y=-10..10. At Y=±10 it
    # overlaps one stop, leaving the other completely clear. A 3 mm nose
    # retains an ear after it springs up by 4–7 mm into the final pocket.
    for name, s, depth in (("front", -1, front), ("rear", 1, rear)):
        for side, x in (("left", -34), ("right", 34)):
            prefix = f"{name}_{side}_"
            _block(inner, prefix + "stop", x, s * 14, s * 19, 12, 59 - depth)
            _block(inner, prefix + "floor", x, s * 26, s * 65, 12, 46)
            _block(inner, prefix + "nose", x, s * 26, s * 29, 59, 70)
            _block(inner, prefix + "roof", x, s * 29, s * 65, 63, 70)

    def failure(data):
        # A first-entry sorting rule. This never changes the mechanical state.
        return "wrong_bin" if direction * data.joint("track_A").qpos[0] <= -0.030 else ""

    def grade(data):
        track, spring = data.joint("track_A"), data.joint("spring_A")
        return bool(
            abs(direction * track.qpos[0] * 1000 - 42) <= 3
            and abs(spring.qpos[0] * 1000 + 6) <= 0.5
            and max(abs(track.qvel[0]), abs(spring.qvel[0])) < 0.01
            and min(roof_loads(data, end)) > 0.5
        )

    witness = _stroke((0, 0, 108), (0, 0, 83, 660), (0, direction * 42, 83, 940))
    return replace(
        base,
        world="".join(_xml(body) for body in root),
        prompt=PROMPT,
        grade=grade,
        failure=failure,
        budget=20,
        reference_skills={"seat": witness},
    )
