"""Frozen Linked Mazes v1 pairs and a reproducible episode order."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

from .layout import Layout, pair, solve

# Smoke is the first development pair. Keep both variants in the same split.
SUITES: dict[str, tuple[int, ...]] = {
    "smoke": (0,),
    "dev": (0, 668, 714, 935, 1886, 2703, 4011, 5864, 9261, 9338),
    "test": (
        179,
        574,
        1533,
        2130,
        2142,
        2364,
        2663,
        3235,
        3371,
        3550,
        3672,
        4361,
        4823,
        5658,
        5811,
        5968,
        6004,
        6355,
        6451,
        6760,
        6863,
        7219,
        7876,
        7897,
        7917,
        8077,
        8409,
        8501,
        9088,
        9206,
    ),
}


@lru_cache(maxsize=256)
def _family(seed: int) -> str:
    """The columns immediately before the single westward step in each optimum."""
    turns = []
    for layout in pair(seed):
        route = solve(layout)
        if route is None or route.count("<") != 1:
            raise ValueError(f"Expected one reversal per variant for seed {seed}")
        turns.append(route[: route.index("<")].count(">"))
    return f"{min(turns)}-{max(turns)}"


@dataclass(frozen=True)
class Case:
    """Evaluator metadata. Keep case identity and geometry out of policy inputs."""

    seed: int
    variant: str
    layout: Layout

    @property
    def id(self) -> str:
        return f"lm-{self.seed:04d}-{self.variant}"

    @property
    def family(self) -> str:
        return _family(self.seed)


def cases(split: str, seeds: tuple[int, ...] | None = None) -> list[Case]:
    """Build both variants per seed. Explicit seeds replace the named suite."""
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
    return sorted(episodes, key=lambda case: sha256(f"suites-v1:{case.id}".encode()).digest())
