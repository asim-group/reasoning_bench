"""Paired mass distributions and the public agent contract for Balance."""

import re
from dataclasses import dataclass, replace
from hashlib import sha256
from random import Random

SUITES = {"smoke": (0,), "dev": tuple(range(10)), "test": tuple(range(100, 130))}
PROBES = (3, 4, 5, 6, 6)
WINDOW_MS = (1200, 800, 480, 320, 320)
BUDGET = max(PROBES) + 1
MARKS = (80, 160, 240)
HOLD_MS = 600
ANGLE_DEG = 1.5
PROMPT = (
    "Find the heaviest of the three grey cubes. Place it on the right so the balance "
    "settles level after release, including any announced movement of the reference."
)
INSTRUCTIONS = (
    "The 100 g reference is 240 mm left of the pivot during tests. Grey cubes 0, 1, 2 "
    "start left to right on the table. Send 'probe ID MM' for one temporary placement "
    "or 'place ID MM' to commit once. MM is the rightward distance from the pivot. "
    "The arm returns a tested cube to its original position before the next action. "
    "The beam pivots freely and starts on its left stop at -18 degrees. A light load "
    "may leave it there. Distances follow the tilted deck. Positive means right side down. "
    "Needle samples, if available, are in degrees at 40 ms intervals from first loaded contact. "
    "At commitment the left reference moves to final_reference_mm before release. "
    "Only the heaviest cube counts. Hold within 1.5 degrees at under 1 degree/s "
    "for 600 ms. Return stop to give up."
)


@dataclass(frozen=True)
class Layout:
    level: int
    masses: tuple[float, float, float]
    final_reference_mm: int = 240
    reference: float = 0.1
    counterweight: float = 0.45
    damping: float = 0.06
    trim_x: float = 0.0

    @property
    def probe_limit(self):
        return PROBES[self.level - 1]

    @property
    def window_ms(self):
        return WINDOW_MS[self.level - 1]

    def public(self):
        return {
            "level": self.level,
            "final_reference_mm": self.final_reference_mm,
            "distances_mm": list(MARKS) if self.level == 1 else [50, 250],
            "rules": (
                "Choose among the three marked distances. Masses are 100, 200 and 300 g.",
                "Choose any integer mm from 50 through 250. Masses are unknown.",
                (
                    "Choose 50–250 integer mm. Pendulum mass and damping are unknown. "
                    "The reference moves only on commitment."
                ),
                (
                    "Choose 50–250 integer mm. In addition to unknown damping and pendulum "
                    "mass, the beam has an internal 40 g weight up to 80 mm from the pivot "
                    "on either side. The reference moves only on commitment."
                ),
                (
                    "Choose 50–250 integer mm. The two heaviest cubes differ by 3–10 g. "
                    "The pivot damping and pendulum mass are unknown. An internal 40 g weight "
                    "is 45–74 mm either side of the pivot. The reference moves only on commitment."
                ),
            )[self.level - 1],
            "probe_window_ms": self.window_ms,
        }


@dataclass(frozen=True)
class Case:
    seed: int
    variant: str
    layout: Layout
    family: str

    @property
    def id(self):
        return f"bal{self.layout.level}-{self.seed:04d}-{self.variant}"


def valid_action(action):
    if not isinstance(action, str) or not re.fullmatch(
        r"(probe|place) [012] [1-9][0-9]{1,2}", action
    ):
        return False
    return 50 <= int(action.split()[2]) <= 250


def pair(seed, *, level=1):
    """Same initial view. Change the heaviest identity, or only the hidden trim."""
    if type(level) is not int or level not in range(1, len(PROBES) + 1):
        raise ValueError("Choose --level 1, 2, 3, 4 or 5")
    if level == 5:
        # Cross two independent interventions. A/B swap the top two masses.
        # The next seed repeats both orders under opposite internal ballast.
        rig, reverse = divmod(seed, 2)
        base = pair(10_000_000 + rig, level=4)[0]
        heavy = max(base.masses)
        gap = (3, 5, 7, 10)[rig % 4]
        masses = list(base.masses)
        first, second = sorted(range(3), key=masses.__getitem__, reverse=True)[:2]
        masses[second] = round(heavy - gap / 1000, 3)
        trim = -base.trim_x if reverse else base.trim_x
        a = replace(base, level=5, masses=tuple(masses), trim_x=trim)
        masses[first], masses[second] = masses[second], masses[first]
        return a, replace(a, masses=tuple(masses))
    rng = Random(f"balance:{level}:{seed}")
    masses = (
        [100, 200, 300]
        if level == 1
        else [
            rng.randint(55, 119),
            rng.randint(135, 192),
            rng.randint(233, 398 if level == 2 else 300),
        ]
    )
    rng.shuffle(masses)
    masses = [m / 1000 for m in masses]
    # The first level has six possible orders. Slightly changing the damper
    # supplies repeat trials without changing any of the nominal masses.
    damping = rng.uniform(0.057, 0.063) if level == 1 else 0.06
    counterweight, distance = 0.45, 240
    if level >= 3:
        counterweight = rng.uniform(0.39, 0.54)
        damping = rng.uniform(0.052, 0.086)
        distance = rng.randint(180, 218)
    trim = rng.choice((-1, 1)) * rng.uniform(0.045, 0.074) if level == 4 else 0.0
    a = Layout(level, tuple(masses), distance, 0.1, counterweight, damping, trim)
    if level < 4:
        i = masses.index(max(masses))
        j = (i + rng.choice((1, 2))) % 3
        masses[i], masses[j] = masses[j], masses[i]
    b = Layout(level, tuple(masses), distance, 0.1, counterweight, damping, -trim)
    return a, b


def cases(split="smoke", seeds=None, *, level=1):
    if seeds is None:
        if split not in SUITES:
            raise ValueError(f"Unknown balance split {split!r}")
        seeds = SUITES[split]
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Provide unique non-negative integer seeds")
    result = []
    for seed in seeds:
        for variant, layout in zip("AB", pair(seed, level=level), strict=True):
            family = ("discrete", "continuous", "transfer", "trim", "close")[level - 1]
            result.append(Case(seed, variant, layout, family))
    return sorted(result, key=lambda case: sha256(case.id.encode()).digest())
