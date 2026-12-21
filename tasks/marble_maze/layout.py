"""Paired rolling mazes with a shared dead-end pit and one distant gate swap."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from functools import cache
from hashlib import sha256
from itertools import pairwise
from random import Random

N = 6
PITCH = 0.036
START = (0, 0)
GOAL = (N - 1, N - 1)

Cell = tuple[int, int]
Edge = tuple[Cell, Cell]


@dataclass(frozen=True)
class Layout:
    edges: frozenset[Edge]
    pit: Cell | None = None
    slots: frozenset[Edge] = frozenset()
    # Directed pairs from a turn towards the cell directly past it.
    runoff: tuple[Edge, ...] = ()
    gate: int | None = None
    grooves: bool = False


def xy(cell: Cell) -> tuple[float, float]:
    """Cell centre in board-local metres. Positive axes point right and up."""
    offset = (N - 1) / 2
    return (cell[0] - offset) * PITCH, (cell[1] - offset) * PITCH


def _neighbors(cell):
    x, y = cell
    for a, b in ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)):
        if 0 <= a < N and 0 <= b < N:
            yield a, b


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def solve(layout: Layout) -> list[Cell]:
    """Shortest cell route including both endpoints, avoiding the pit."""
    queue = deque([[START]])
    seen = {START, layout.pit}
    seen.update(past for _, past in layout.runoff)
    while queue:
        path = queue.popleft()
        if path[-1] == GOAL:
            return path
        for nxt in _neighbors(path[-1]):
            if nxt not in seen and _edge(path[-1], nxt) in layout.edges:
                seen.add(nxt)
                queue.append([*path, nxt])
    raise ValueError("Maze has no route to the goal")


def _turns(path):
    return sum(a[0] != c[0] and a[1] != c[1] for a, c in zip(path, path[2:]))


@cache
def _routes():
    """Pair two simple paths in opposite triangles, disjoint except at endpoints."""
    upper = defaultdict(list)

    def visit(path):
        x, y = path[-1]
        steps = len(path) - 1
        if steps + sum(GOAL) - x - y > 16:
            return
        if path[-1] == GOAL:
            if steps >= 12 and _turns(path) >= 7:
                upper[steps].append(path)
            return
        for cell in _neighbors(path[-1]):
            if cell[0] <= cell[1] and cell not in path:
                visit((*path, cell))

    visit((START,))
    pairs = defaultdict(list)
    for steps, paths in upper.items():
        for path in paths:
            lower = tuple((y, x) for x, y in path)
            inside = frozenset(lower[1:-1])
            for other in paths:
                if path != other and inside.isdisjoint(other):
                    pairs[steps].append((other, lower))
    return pairs


def pair(seed: int, *, maze: str = "classic") -> tuple[Layout, Layout]:
    """Each partner breaks a different side of a single cycle, creating a tree."""
    if maze == "precision":
        from .precision import precision_pair

        return precision_pair(seed)
    if maze in ("runoff", "turnstile", "escapement"):
        from .runoff import runoff_pair

        boards = runoff_pair(seed)
        if maze in ("turnstile", "escapement"):
            rng = Random(f"pivot:{seed}")
            board = replace(rng.choice(boards), grooves=maze == "escapement")
            a, b = rng.sample((-1, 1), 2)
            return replace(board, gate=a), replace(board, gate=b)
        return boards
    if maze != "classic":
        raise ValueError(
            f"Unknown maze {maze!r}. Choose classic, precision, runoff, turnstile or escapement"
        )
    rng = Random(seed)
    north, east = rng.choice(_routes()[rng.choice((12, 14, 16))])
    edges = {_edge(a, b) for path in (north, east) for a, b in pairwise(path)}
    used = set(north) | set(east)
    # Each new cell attaches to exactly one existing cell. The final leaf set
    # contains at least one off-route location even on a 32-cell cycle.
    leaves = set()
    while len(used) < N * N:
        options = [(a, b) for a in sorted(used) for b in _neighbors(a) if b not in used]
        parent, cell = rng.choice(options)
        used.add(cell)
        edges.add(_edge(parent, cell))
        leaves.discard(parent)
        leaves.add(cell)
    pit = rng.choice(sorted(leaves))

    def close(path):
        gates = [_edge(a, b) for a, b in pairwise(path[:-1]) if min(sum(a), sum(b)) >= 5]
        return Layout(frozenset(edges - {rng.choice(gates)}), pit)

    a, b = close(north), close(east)
    return (a, b) if rng.randrange(2) else (b, a)


# Smoke is a development subset. The 80 dev/test routes are all distinct.
SUITES: dict[str, tuple[int, ...]] = {
    "smoke": (0,),
    "dev": (0, 2159, 2973, 3359, 5279, 5605, 7882, 8752, 9428, 9680),
    "test": (
        615,
        1059,
        1350,
        1553,
        1588,
        2047,
        2407,
        2549,
        2974,
        3573,
        4039,
        4557,
        4703,
        5098,
        5180,
        5655,
        5712,
        6642,
        7149,
        7350,
        7357,
        7638,
        7777,
        8031,
        8042,
        8248,
        8644,
        8762,
        9656,
        9803,
    ),
}


@dataclass(frozen=True)
class Case:
    seed: int
    variant: str
    layout: Layout
    family: str
    maze: str = "classic"
    # Only the inertia comparison pairs two constructions on the same board.
    paired_ball: str | None = None

    @property
    def id(self) -> str:
        prefix = {
            "classic": "mm",
            "precision": "mp",
            "runoff": "mr",
            "turnstile": "mt",
            "escapement": "me",
        }[self.maze]
        if self.paired_ball:
            prefix = "mi"
        return f"{prefix}-{self.seed:04d}-{self.variant}"


def cases(
    split: str = "smoke",
    seeds: tuple[int, ...] | None = None,
    *,
    maze: str = "classic",
    ball: str | None = None,
) -> list[Case]:
    """Return both variants. A family is the sorted pair of route turn counts."""
    suites = SUITES
    if ball is not None and (maze != "runoff" or ball not in ("solid", "shell", "paired")):
        raise ValueError("Choose solid, shell or paired balls with --maze runoff")
    if maze in ("precision", "runoff", "turnstile", "escapement"):
        from .precision import PRECISION_SUITES

        suites = PRECISION_SUITES
    if seeds is None:
        if split not in suites:
            raise ValueError(f"Unknown suite {split!r}. Choose from {', '.join(suites)}")
        seeds = suites[split]
    if not seeds:
        raise ValueError("Provide at least one seed")
    if any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Seeds must be nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds would repeat case IDs")
    episodes = []
    for seed in seeds:
        layouts = pair(seed, maze=maze)
        if ball == "paired":
            # Draw the route and order independently of evaluation order.
            rng = Random(f"inertia:{seed}")
            layout = rng.choice(layouts)
            turns = _turns(solve(layout))
            for label, kind in zip("AB", rng.sample(("solid", "shell"), 2), strict=True):
                episodes.append(Case(seed, label, layout, f"{turns}-{turns}", maze, kind))
            continue
        low, high = sorted(_turns(solve(layout)) for layout in layouts)
        for variant, layout in zip("AB", layouts, strict=True):
            episodes.append(Case(seed, variant, layout, f"{low}-{high}", maze))
    return sorted(episodes, key=lambda case: sha256(f"marble:{case.id}".encode()).digest())
