"""Paired starting clusters and four recessed sockets, in tray-local metres."""

from dataclasses import dataclass
from hashlib import sha256
from math import cos, sin
from random import Random

BUDGET = 1200
SEAT_RADIUS = 0.0045
SPEED_LIMIT = 0.015
DWELL_MS = 400
DEPTH = 0.0011
WIDE_HALF_WIDTH = 0.013
SHALLOW_DEPTH = 0.0004
DEEP_DEPTH = 0.0009
SUITES = {"smoke": (0,), "dev": tuple(range(10)), "test": tuple(range(100, 130))}
CORNERS = ((-1, -1), (-1, 1), (1, 1), (1, -1))
Point = tuple[float, float]


@dataclass(frozen=True)
class Layout:
    marbles: tuple[Point, ...]
    pockets: tuple[Point, ...]
    depth: float = DEPTH
    staggered: bool = False
    shallow_pair: tuple[int, int] | None = None
    guarded: bool = False

    def depths(self):
        if self.shallow_pair is None:
            return (self.depth,) * 4
        if not self.staggered or self.shallow_pair not in ((0, 2), (1, 3)):
            raise ValueError("Wide pockets require opposite shallow inserts on the pinwheel")
        return tuple(SHALLOW_DEPTH if i in self.shallow_pair else self.depth for i in range(4))


@dataclass(frozen=True)
class Case:
    seed: int
    variant: str
    layout: Layout
    family: str
    paired_ball: str | None = None

    @property
    def id(self):
        prefix = "fs" if self.layout.staggered else "fm"
        if self.layout.shallow_pair:
            prefix = "fh"
        if self.layout.guarded:
            prefix = "fd"
        return f"{prefix}-{self.seed:04d}-{self.variant}"


def pair(seed: int) -> tuple[Layout, Layout]:
    """Mirror the cluster and move the seats inward on harder, shallow pairs."""
    rng = Random(f"four-marbles:{seed}")
    pockets = tuple(
        (sx * rng.uniform(0.091, 0.093), sy * rng.uniform(0.091, 0.093)) for sx, sy in CORNERS
    )
    x0, y0 = rng.uniform(-0.009, 0.009), rng.uniform(-0.009, 0.009)
    angle = rng.uniform(-0.5, 0.5)
    span = rng.uniform(0.011, 0.015) if seed % 2 == 0 else rng.uniform(0.016, 0.022)
    marbles = []
    for sx, sy in CORNERS:
        # Even the closest neighbours have 18 mm separation for 12 mm marbles.
        x = sx * span + rng.uniform(-0.002, 0.002)
        y = sy * span + rng.uniform(-0.002, 0.002)
        marbles.append((x0 + x * cos(angle) - y * sin(angle), y0 + x * sin(angle) + y * cos(angle)))
    mirror = tuple((-x, y) for x, y in reversed(marbles))
    if seed % 2:

        def inset(amount):
            return tuple(
                (x - sx * amount, y - sy * amount)
                for (x, y), (sx, sy) in zip(pockets, CORNERS, strict=True)
            )

        depth = rng.uniform(0.00095, 0.00098)
        return (
            Layout(tuple(marbles), inset(0.001), depth),
            Layout(mirror, inset(0.003), depth - 0.00005),
        )
    return Layout(tuple(marbles), pockets), Layout(mirror, pockets)


def cases(split="smoke", seeds=None, *, paired=False, maze="classic"):
    if maze == "deflect":
        from .stagger import deflect as layouts
    elif maze == "shallow":
        from .stagger import shallow as layouts
    elif maze == "stagger":
        from .stagger import pair as layouts
    elif maze == "classic":
        layouts = pair
    else:
        raise ValueError("Choose classic, stagger, shallow or deflect for Four Marbles")
    if seeds is None:
        if split not in SUITES:
            raise ValueError(f"Unknown suite {split!r}. Choose from {', '.join(SUITES)}")
        seeds = SUITES[split]
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Provide unique non-negative integer seeds")
    episodes = []
    for seed in seeds:
        family = "compact" if seed % 2 == 0 else "spread"
        if paired:
            # Use identical starts and pockets. Swap only the two hollow spheres.
            layout = layouts(seed)[0]
            patterns = ("diagonal", "opposite")
            if Random(f"four-inertia:{seed}").getrandbits(1):
                patterns = patterns[::-1]
            for label, pattern in zip("AB", patterns, strict=True):
                episodes.append(Case(seed, label, layout, family, pattern))
            continue
        for variant, layout in zip("AB", layouts(seed), strict=True):
            episodes.append(Case(seed, variant, layout, family))
    return sorted(episodes, key=lambda case: sha256(case.id.encode()).digest())
