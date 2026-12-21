"""Interior pockets with alternating long and short reaches on a common tray."""

from dataclasses import replace
from random import Random

from .layout import CORNERS, DEEP_DEPTH, Layout
from .layout import pair as original_pair

# Millimetres in the deck frame. The 18 mm square recesses lie well inside
# the rails. Each side has two non-overlapping rows for the native slab cuts.
_BASE = ((-72, -35), (-44, 76), (67, 49), (31, -68))


def pair(seed: int) -> tuple[Layout, Layout]:
    """Reuse the two starting clusters and change the hand of the pocket pattern.

    Each pair shares a depth. The starts reflect across X=0 as usual, while
    the seats reflect across Y=0, so mirroring every tilt cannot map A to B.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a non-negative integer seed")
    rng = Random(f"four-stagger:{seed}")
    turns = rng.randrange(4)
    hand = rng.choice((-1, 1))
    depth = rng.randint(48, 56) / 100_000
    positions = []
    for x, y in _BASE:
        x += rng.randint(-4, 4)
        y += rng.randint(-4, 4)
        for _ in range(turns):
            x, y = -y, x
        positions.append((x / 1000, hand * y / 1000))

    def seats(direction):
        by_quadrant = {
            (1 if x > 0 else -1, 1 if y * direction > 0 else -1): (x, y * direction)
            for x, y in positions
        }
        return tuple(by_quadrant[key] for key in CORNERS)

    a, b = original_pair(seed)
    return (
        Layout(a.marbles, seats(1), depth, staggered=True),
        Layout(b.marbles, seats(-1), depth, staggered=True),
    )


def shallow(seed: int) -> tuple[Layout, Layout]:
    """Widen the mouths. Reflect the shallow diagonal along with the seats."""
    a, b = pair(seed)
    diagonals = ((0, 2), (1, 3))
    k = Random(f"four-pockets:{seed}").getrandbits(1)
    return (
        replace(a, depth=DEEP_DEPTH, shallow_pair=diagonals[k]),
        replace(b, depth=DEEP_DEPTH, shallow_pair=diagonals[1 - k]),
    )


def deflect(seed: int) -> tuple[Layout, Layout]:
    """Add two outward-facing channels without changing the Shallow start."""
    a, b = shallow(seed)
    return replace(a, guarded=True), replace(b, guarded=True)
