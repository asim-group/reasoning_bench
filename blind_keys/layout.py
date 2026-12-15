"""Blind Keys assignments. IDs 0–2 are the near row, 3–5 the far row."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from itertools import pairwise, permutations
from random import Random


def xy(index: int) -> tuple[float, float]:
    """Return a key centre in board-local metres, from left to right in each row."""
    if type(index) is not int or not 0 <= index < 6:
        raise ValueError("Expected a key ID from 0 to 5")
    return (index % 3 - 1) * 0.035, -0.019 if index < 3 else 0.019


@dataclass(frozen=True)
class Layout:
    """Key IDs from softest to hardest. The first entry has stiffness rank zero."""

    order: tuple[int, ...]


def _changes(order):
    return sum(a // 3 != b // 3 for a, b in pairwise(order))


@cache
def _orders():
    groups = {changes: [] for changes in range(1, 6)}
    for order in permutations(range(6)):
        groups[_changes(order)].append(order)
    return groups


def pair(seed: int) -> tuple[Layout, Layout]:
    """Draw two permutations with equal row changes and no common key at any rank."""
    rng = Random(seed)
    group = _orders()[rng.randint(1, 5)]
    first = rng.choice(group)
    alternatives = [order for order in group if all(a != b for a, b in zip(order, first))]
    return Layout(first), Layout(rng.choice(alternatives))


# Every key appears at every rank ten times across test and three or four
# times across dev. Smoke is a development subset. Keep partners together.
SUITES: dict[str, tuple[int, ...]] = {
    "smoke": (0,),
    "dev": (0, 1832, 3777, 5064, 5278, 7494, 7818, 7936, 8878, 9853),
    "test": (
        417,
        702,
        1291,
        1447,
        1450,
        1677,
        1862,
        2710,
        2858,
        2904,
        3674,
        4474,
        4508,
        4714,
        4738,
        4769,
        5169,
        5191,
        5688,
        6617,
        6624,
        6687,
        7294,
        7574,
        8458,
        8661,
        9115,
        9229,
        9784,
        9958,
    ),
}


@dataclass(frozen=True)
class Case:
    seed: int
    variant: str
    layout: Layout

    @property
    def id(self) -> str:
        return f"bk-{self.seed:04d}-{self.variant}"

    @property
    def family(self) -> str:
        return f"rows-{_changes(self.layout.order)}"


def cases(split: str = "smoke", seeds: tuple[int, ...] | None = None) -> list[Case]:
    """Build paired cases. Explicit seeds replace the named suite."""
    if seeds is None:
        if split not in SUITES:
            raise ValueError(f"Unknown suite {split!r}. Choose from {', '.join(SUITES)}")
        seeds = SUITES[split]
    if not seeds:
        raise ValueError("Provide at least one seed")
    if any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Seeds must be nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds would repeat case IDs")
    episodes = [
        Case(seed, variant, layout)
        for seed in seeds
        for variant, layout in zip("AB", pair(seed), strict=True)
    ]
    return sorted(episodes, key=lambda case: sha256(f"blind-v1:{case.id}".encode()).digest())
