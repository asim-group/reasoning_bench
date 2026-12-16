"""Paired routes where the ball must leave a corridor before its end wall."""

from collections import defaultdict
from functools import cache
from itertools import pairwise
from random import Random

from .layout import GOAL, START, Layout, N, _edge, _neighbors, _turns

# Distinct solutions across 40 pairs. Reserve the 9/10-turn family for development.
PRECISION_SUITES = {
    "smoke": (0,),
    "dev": (0, 364, 401, 500, 833, 1330, 1838, 3243, 3458, 4654),
    "test": (
        53,
        249,
        686,
        1141,
        1229,
        1246,
        1532,
        1669,
        1858,
        1916,
        1930,
        1967,
        2784,
        3032,
        3052,
        3177,
        3343,
        3656,
        3828,
        3898,
        3947,
        4123,
        4137,
        4177,
        4208,
        4364,
        4570,
        4574,
        4643,
        4705,
    ),
}


def _paths(path):
    """Simple routes of 12 or 14 steps, starting north. Transpose for east."""
    x, y = path[-1]
    steps = len(path) - 1
    if steps + sum(GOAL) - x - y > 14:
        return
    if path[-1] == GOAL:
        if steps >= 12 and _turns(path) >= 7:
            yield path
        return
    for cell in _neighbors(path[-1]):
        if cell not in path:
            yield from _paths((*path, cell))


def _openings(path, occupied):
    """A side exit requires a free cell straight ahead to catch overshoots."""
    for a, b, c in zip(path, path[1:], path[2:]):
        past = (2 * b[0] - a[0], 2 * b[1] - a[1])
        if min(past) >= 0 and max(past) < N and past not in occupied:
            yield b, past, c


@cache
def _catalog():
    # The branches split at START, then rejoin before a common final section.
    # Index by common suffix so the search never needs all pairs of paths.
    paths = list(_paths((START, (0, 1))))
    east = defaultdict(list)
    for path in paths:
        other = tuple((y, x) for x, y in path)
        for i in range(6, len(other) - 1):
            if sum(other[i]) >= 6:  # Both gates stay under the hard cover.
                east[i, other[i:]].append(other)

    pairs = []
    for a in paths:
        for i in range(6, len(a) - 1):
            prefix = set(a[1:i])
            for b in east.get((i, a[i:]), ()):
                if not prefix.isdisjoint(b[1:i]):
                    continue
                used = set(a + b)
                left = set(_openings(a, used))
                if len(left) < 5:
                    continue
                right = set(_openings(b, used))
                if len(right) < 5 or not left & right:
                    continue
                # Attaching one pocket twice would create a shortcut.
                if len({past for _, past, _ in left | right}) == len(left | right):
                    pairs.append((i, a, b))
    return tuple(pairs)


def precision_pair(seed: int) -> tuple[Layout, Layout]:
    rng = Random(f"mp:{seed}")
    catalog = _catalog()
    i, north, east = catalog[rng.randrange(len(catalog))]
    used = set(north + east)
    left = set(_openings(north, used))
    right = set(_openings(east, used))
    # Both variants put the hole just beyond the same compulsory turn.
    pit = rng.choice(sorted(past for _, past, _ in left & right))
    swap = rng.randrange(2)
    edges = {_edge(a, b) for path in (north, east) for a, b in pairwise(path)}
    slots = frozenset(_edge(b, c) for b, _, c in left | right)
    for b, past, _ in left | right:
        edges.add(_edge(b, past))
        used.add(past)
    while len(used) < N * N:
        options = [(a, b) for a in sorted(used) if a != pit for b in _neighbors(a) if b not in used]
        parent, cell = rng.choice(options)
        used.add(cell)
        edges.add(_edge(parent, cell))

    def close(path):
        open_edges = frozenset(edges - {_edge(path[i - 1], path[i])})
        return Layout(open_edges, pit, slots & open_edges)

    a, b = close(north), close(east)
    return (a, b) if swap else (b, a)
