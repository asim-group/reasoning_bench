"""Shuttle insert with a visual index, directional engraving and an asymmetric slot."""

from dataclasses import dataclass
from math import pi
from random import Random

from . import pendulum_optics as look
from . import rail_hurdle
from .assembly import mm

SEEDS = range(64, 160)
BALLAST = range(96, 128)
DWELL_MS = 100
DEADLINE = (6000, 4800, 3800)
STOP_MM = 3


@dataclass(frozen=True)
class Insert:
    station: int
    direction: int
    clearance: int
    target: int
    depth: float


def insert(seed):
    if seed not in SEEDS:
        raise ValueError("Unknown Reversing Rail shuttle seed")
    if seed in rail_hurdle.SEEDS:
        return insert(rail_hurdle.original(seed))
    if seed in BALLAST:
        # Cross two hidden loads with both return clearances. Keep the
        # geometry fixed within each quartet, including the painted arrow.
        group, member = divmod(seed - BALLAST.start, 4)
        route = insert(SEEDS.start + 2 * group)
        rng = Random(f"rail-ballast-v1:{group}")
        depths = (20, 66.45) if group < 2 else (rng.uniform(15, 24), rng.uniform(60, 69))
        gap = (2, 8)[(member // 2) ^ rng.getrandbits(1)]
        depth = depths[(member % 2) ^ rng.getrandbits(1)]
        return Insert(route.station, route.direction, gap, route.target, depth)
    pair = (seed - SEEDS.start) // 2
    rng = Random(f"rail-shuttle-v1:{pair}")
    if pair < 2:
        return Insert(-35, 1 if pair == 0 else -1, (2, 8)[seed % 2], 85, 66.45)
    return Insert(
        -rng.randrange(25, 56, 5),
        rng.choice((-1, 1)),
        (2, 8)[(seed % 2) ^ rng.getrandbits(1)],
        rng.randrange(65, 101, 5),
        rng.uniform(*rng.choice(((15, 24), (60, 69)))),
    )


def fixture(spec):
    """The ruler is in the front plane of the pendulum, at Y=26 mm."""
    x = spec.station
    parts = f"""<geom type="box" name="index_tile" pos="{mm(x, 25.79, 10)}"
             size=".005 .0001 .008" material="catch_latch"
             mass="0" contype="0" conaffinity="0"/>"""
    parts += look._plate(x, 25.62, 10, 1.2, 0.1, 15, "catch_index")
    parts += look._plate(x, 36, 19.1, 10, 19, 0.2, "catch_latch")
    parts += look._plate(x, 36, 19.25, 1.2, 19, 0.1, "catch_index")
    # The collar on the guide rods intercepts only the front slider. Its
    # left face is beyond the goal by half a carriage plus STOP_MM.
    collar = spec.target + 25 + STOP_MM + 5
    parts += f"""<geom name="rail_collar" type="box"
        pos="{mm(collar, 70, 110)}" size=".005 .022 .013"
        material="catch_stop" contype="1" conaffinity="2"/>"""
    parts += look._plate(collar, 47.9, 110, 5, 0.2, 24, "catch_finish")
    parts += look._bolt(collar, 47.8, 110, 2.5)
    # Engraved legend outside the range of the station and target.
    parts += look._plate(-143, 25.75, 10, 43, 0.4, 17, "catch_stop")
    parts += look._plate(-143, 25.48, 10, 28, 0.12, 2.4, "catch_index")
    for s in (-1, 1):
        parts += f"""<geom type="box" pos="{mm(-143 + spec.direction * 11, 25.47, 10 + s * 3)}"
            euler="0 {s * spec.direction * pi / 4} 0" size=".0047 .00006 .0012"
            material="catch_index" mass="0" contype="0" conaffinity="0"/>"""
    return parts


def instruction():
    return (
        "First keep the centre of the BLUE carriage inside the 10 mm amber mark "
        "on the ruler for 100 continuous ms. Read the mark from the camera. "
        "Then reverse and deliver to the teal mark. The white arrow at the left "
        "of the scale shows which way to move the handle for rightward travel. "
        "The gearing is 1:1 in magnitude. The drive pin starts with 4 mm of free "
        "travel toward the left and either 2 or 8 mm toward the right, measured "
        "at the output. Expect slack when reversing. Both sliders must be below "
        f"5 mm/s during the final hold. Avoid the red stop {STOP_MM} mm beyond the goal. "
    )


def reference(spec):
    """Private calibration for the two index and return strokes."""
    d = spec.direction
    end = (spec.target + spec.clearance) * d
    return [
        ((spec.station - 6) * d, 150, 143, 24, 980),
        ((spec.station + 10) * d, 150, 143, 24, 450),
        (end, 150, 143, 24, 1450),
        (end + (1.5 if d > 0 else -2), 150, 170, 48, 110),
    ]
