"""Collision boxes for the union of the walls and the two lips of each slot."""

from itertools import chain, pairwise


def disjoint(wall_boxes, slot_boxes):
    """Cover the original footprint once, with no overlapping box interiors.

    Use these boxes only for contact. Retain the original pieces for rendering
    so joining two rails under a cover cannot affect visible faces or shading.
    """
    boxes = []
    cuts = set()
    height = None
    for (x, y, z), (hx, hy, hz) in chain(wall_boxes, slot_boxes):
        if height is None:
            height = z, hz
        if height != (z, hz):
            raise ValueError("Rails must share a vertical extent")
        # Cell and slot arithmetic can differ by a few floating-point ulps at
        # shared endpoints. All physical edges are on a half-millimetre grid.
        left, right, low, high = (round(v, 10) for v in (x - hx, x + hx, y - hy, y + hy))
        boxes.append((left, right, low, high))
        cuts.update((low, high))

    # Unify occupied intervals within each strip. Identical runs in neighboring
    # strips also form a single box, avoiding seams along straight rails.
    spans = {}
    boxes.sort()
    for bottom, top in pairwise(sorted(cuts)):
        runs = []
        for left, right, low, high in boxes:
            if low >= top or high <= bottom:
                continue
            if runs and left <= runs[-1][1]:
                runs[-1][1] = max(right, runs[-1][1])
            else:
                runs.append([left, right])
        for left, right in runs:
            strips = spans.setdefault((left, right), [])
            if strips and strips[-1][1] == bottom:
                strips[-1][1] = top
            else:
                strips.append([bottom, top])

    for (left, right), strips in spans.items():
        for bottom, top in strips:
            yield (
                ((left + right) / 2, (bottom + top) / 2, height[0]),
                ((right - left) / 2, (top - bottom) / 2, height[1]),
            )
