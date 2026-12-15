"""Reproducible paired mazes and a unit-cost discrete reference planner.

Each board starts with two equally short paths, one going north and the other
south. Both require one westward step, at different columns. On the right
board we close a distant edge on one path or the other. The matching left
path can share all eight horizontal steps with the surviving right path.

For board path lengths L and R, every solution needs at least L-8 left and
R-8 right vertical moves, plus eight horizontal moves. Deleting loops from
either pin's projected walk proves those bounds. They are attained together
only when the westward steps match. Thus the optimal left fork reverses
between variants. A wrong turn is recoverable with extra moves. These claims
concern discrete actions, not continuous-time optimality in the simulator.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from random import Random

W, H = 7, 5
START = (0, 2, 2)
GOAL = (6, 2, 2)
MOVES = "><UDud"

Cell = tuple[int, int]
Edge = tuple[Cell, Cell]
State = tuple[int, int, int]
Path = tuple[Cell, ...]


@dataclass(frozen=True)
class Layout:
    left: frozenset[Edge]
    right: frozenset[Edge]


def _edge(a: Cell, b: Cell) -> Edge:
    return (a, b) if a < b else (b, a)


def advance(layout: Layout, state: State, move: str) -> State | None:
    """Apply one action. Horizontal travel requires both passages to be open."""
    x, left, right = state
    if move in (">", "<"):
        dest = x + (1 if move == ">" else -1)
        if (
            _edge((x, left), (dest, left)) in layout.left
            and _edge((x, right), (dest, right)) in layout.right
        ):
            return dest, left, right
    elif move in ("U", "D"):
        dest = left + (1 if move == "U" else -1)
        if _edge((x, left), (x, dest)) in layout.left:
            return x, dest, right
    elif move in ("u", "d"):
        dest = right + (1 if move == "u" else -1)
        if _edge((x, right), (x, dest)) in layout.right:
            return x, left, dest
    else:
        raise ValueError(f"Unknown move {move!r}")
    return None


def solve(layout: Layout, start: State = START) -> str | None:
    """Return one shortest action sequence, or None for an unreachable goal."""
    queue = deque([(start, "")])
    seen = {start}
    while queue:
        state, route = queue.popleft()
        if state == GOAL:
            return route
        for move in MOVES:
            nxt = advance(layout, state, move)
            if nxt is not None and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, route + move))
    return None


def _mirror(path: Path) -> Path:
    return tuple((x, H - 1 - y) for x, y in path)


def _north_paths(turn: int):
    """Enumerate short simple paths with a prescribed single westward step."""
    columns = (*range(turn + 1), *range(turn - 1, W))

    def visit(path: Path, index: int):
        x, y = path[-1]
        remaining = len(columns) - index - 1
        if len(path) - 1 + remaining + abs(y - 2) > 16:
            return
        if (x, y) == (6, 2):
            if not remaining:
                yield path
            return
        if remaining:
            cell = (columns[index + 1], y)
            if cell not in path:
                yield from visit(path + (cell,), index + 1)
        for row in (y - 1, y + 1):
            if 0 <= row < H and (x, row) not in path:
                yield from visit(path + ((x, row),), index)

    yield from visit(((0, 2), (0, 3)), 0)


@cache
def _templates():
    """Group disjoint paths by the two columns at which the pin can turn."""
    paths = {turn: defaultdict(list) for turn in range(2, W)}
    for turn, lengths in paths.items():
        for path in _north_paths(turn):
            lengths[len(path)].append(path)
    groups = defaultdict(list)
    for early, lengths in paths.items():
        for late in range(early + 1, W):
            for length, north in lengths.items():
                for path in paths[late][length]:
                    lower = _mirror(path)
                    interior = frozenset(lower[1:-1])
                    for upper in north:
                        if interior.isdisjoint(upper):
                            groups[early, late].append((upper, lower))
    return groups


def _board(rng, templates):
    paths = rng.choice(templates)
    if rng.randrange(2):
        paths = tuple(map(_mirror, paths))
    edges = {_edge(a, b) for path in paths for a, b in pairwise(path)}
    # Attach each unused cell once, creating dead ends without shortcuts.
    used = set(paths[0]) | set(paths[1])
    while len(used) < W * H:
        frontier = []
        for x, y in sorted(used - {(0, 2), (6, 2)}):
            for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= a < W and 0 <= b < H and (a, b) not in used:
                    frontier.append(((x, y), (a, b)))
        origin, cell = rng.choice(frontier)
        edges.add(_edge(origin, cell))
        used.add(cell)
    return frozenset(edges), paths


def pair(seed: int) -> tuple[Layout, Layout]:
    """Swap one opening at x >= 4 on the right, with the left board fixed."""
    rng = Random(seed)
    groups = _templates()
    templates = groups[rng.choice(sorted(groups))]
    left, _ = _board(rng, templates)
    right, paths = _board(rng, templates)
    if rng.randrange(2):
        paths = paths[::-1]
    variants = []
    for path in paths:
        gates = [_edge(a, b) for a, b in pairwise(path) if min(a[0], b[0]) >= 4]
        variants.append(Layout(left, right - {rng.choice(gates)}))
    return variants[0], variants[1]
