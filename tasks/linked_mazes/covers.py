"""Static overhead masks and a discrete policy using only motion feedback."""

from collections import Counter
from functools import cache
from heapq import heappop, heappush

from .layout import GOAL, H, W
from .scene import PITCH, SPAN


def make_covers(layout, mode) -> list[tuple[float, float, float, float]]:
    """World XY centre and half-size for each plate. Placement never reads the map."""
    p, right, top = PITCH, SPAN / 2, 2.6 * PITCH
    if mode == "none":
        return []
    if mode == "partial":
        return [(-right, 0, 0.8 * p, top), (right + 1.5 * p, 0, 0.7 * p, top)]
    if mode != "hard":
        raise ValueError(f"Unknown occlusion mode {mode!r}")

    # All gates have both endpoints at column 4 or farther right. The earliest
    # wall starts at column 3.4375, including its half-thickness. Wrap a fixed
    # cover around the goal, leaving the 6 mm disk visible inside a 6.4 mm gap.
    start = right + 0.25 * p
    end = right + 3.6 * p
    gap = 0.0064
    cut = right + 3 * p - gap
    return [
        (-right, 0, 1.35 * p, top),
        ((start + end) / 2, (top + gap) / 2, (end - start) / 2, (top - gap) / 2),
        ((start + end) / 2, -(top + gap) / 2, (end - start) / 2, (top - gap) / 2),
        ((start + cut) / 2, 0, (cut - start) / 2, gap),
    ]


@cache
def _moves(state):
    """Possible transitions on an empty board, with the passages they need."""
    x, left, right = state
    options = []
    for action, dx in ((">", 1), ("<", -1)):
        if 0 <= x + dx < W:
            column = min(x, x + dx)
            passages = (("L", column, left), ("R", column, right))
            options.append((action, (x + dx, left, right), passages))
    for action, dy in (("U", 1), ("D", -1)):
        if 0 <= left + dy < H:
            passages = (("V", x, min(left, left + dy)),)
            options.append((action, (x, left + dy, right), passages))
        if 0 <= right + dy < H:
            passages = (("v", x, min(right, right + dy)),)
            options.append((action.lower(), (x, left, right + dy), passages))
    return options


class Probe:
    """Explore with optimistic A* and within-episode memory of blocked moves."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.open = set()
        self.failed = set()
        self.last = None

    def act(self, obs):
        state = tuple(obs["state"])
        if obs["moved"] is None:
            self.reset()
        elif self.last:
            if obs["moved"]:
                self.open.update(self.last)
            else:
                self.failed.add(self.last)
        if state == GOAL:
            return "stop"
        # A horizontal failure identifies a specific wall only once the other
        # passage has been confirmed open. Vertical attempts test just one pin.
        walls = set()
        uncertain = Counter()
        for failed in self.failed:
            unknown = set(failed) - self.open
            if len(unknown) == 1:
                walls.update(unknown)
            else:
                uncertain.update(unknown)
        queue = [(0, 0, 0, state, None)]
        best = {state: 0}
        serial = 0
        while queue:
            _, _, cost, cell, first = heappop(queue)
            if best[cell] != cost:
                continue
            if cell == GOAL:
                move, self.last = first
                return move
            for action, nxt, passages in _moves(cell):
                if passages in self.failed or not walls.isdisjoint(passages):
                    continue
                # Prefer unexplored moves to retracing a known passage. Penalize
                # unconfirmed edges involved in ambiguous two-pin collisions.
                new = cost + (2 if self.open.issuperset(passages) else 1)
                if len(passages) == 2:
                    new += 2 * (uncertain[passages[0]] + uncertain[passages[1]])
                if nxt in best and new >= best[nxt]:
                    continue
                best[nxt] = new
                serial += 1
                step = first or (action, passages)
                h = GOAL[0] - nxt[0] + abs(nxt[1] - GOAL[1]) + abs(nxt[2] - GOAL[2])
                heappush(queue, (new + h, serial, new, nxt, step))
        return "stop"
