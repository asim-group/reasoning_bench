"""Precision layouts with open drops just beyond each off-axis exit."""

from dataclasses import replace
from itertools import pairwise

from .layout import solve, xy
from .precision import _openings, precision_pair


def runoff_pair(seed):
    """Keep the original gate swap and put the same holes on both decks."""
    variants = precision_pair(seed)
    paths = [solve(layout) for layout in variants]
    occupied = set(paths[0] + paths[1])
    turns = {(p, q) for path in paths for p, q, _ in _openings(path, occupied)}
    return tuple(replace(v, pit=None, runoff=tuple(sorted(turns))) for v in variants)


def apertures(turns):
    """Bounds in metres. The near lip starts 12 mm past the turn centre."""
    for cell, past in turns:
        # Integer millimetres keep nominally shared slab boundaries identical.
        x, y = (round(value * 1000) for value in xy(cell))
        dx, dy = past[0] - cell[0], past[1] - cell[1]
        x, y = x + 27 * dx, y + 27 * dy
        w, h = (15, 12) if dx else (12, 15)
        yield ((x - w) / 1000, (y - h) / 1000, (x + w) / 1000, (y + h) / 1000)


def slabs(holes, extent):
    """Tile the solid deck with non-overlapping rectangles around the cuts."""
    cuts = sorted({-extent, extent} | {x for a, _, b, _ in holes for x in (a, b)})
    for left, right in pairwise(cuts):
        y = -extent
        for low, high in sorted((b, d) for a, b, c, d in holes if a < right and c > left):
            if low > y:
                yield left, y, right, low
            y = max(y, high)
        if y < extent:
            yield left, y, right, extent
