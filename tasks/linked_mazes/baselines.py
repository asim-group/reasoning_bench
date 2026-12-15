"""Map baselines and an overhead RGB reader calibrated to the fixed camera."""

from collections import deque

import numpy as np

from .layout import GOAL, MOVES, START, H, Layout, W, advance


def distances(edges):
    """Single-pin geodesic distance, ignoring all constraints on the other pin."""
    neighbors = {}
    for a, b in sorted(edges):
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    target = GOAL[:2]
    result = {target: 0}
    queue = deque([target])
    while queue:
        cell = queue.popleft()
        for other in neighbors[cell]:
            if other not in result:
                result[other] = result[cell] + 1
                queue.append(other)
    return result


def greedy(board):
    """Both maps are visible. Take the greatest strict decrease. Break ties in MOVES order."""
    left, right = distances(board.left), distances(board.right)

    def cost(s):
        return left[s[:2]] + right[s[0], s[2]]

    state = START
    route = ""
    while state != GOAL:
        options = [(m, nxt) for m in MOVES if (nxt := advance(board, state, m)) is not None]
        if not options:
            break
        move, nxt = min(options, key=lambda step: cost(step[1]))
        if cost(nxt) >= cost(state):
            break
        state = nxt
        route += move
    return route


def detect(rgb):
    """Read wall edges from the initial overhead photograph without simulator state."""
    if rgb.shape != (352, 1056, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected the calibrated 1056 × 352 overhead RGB camera")
    height, width = rgb.shape[:2]
    # The 140 mm vertical field of view includes the 80 mm board. Probe away
    # from the edge midpoint so the horizontal bridge doesn't hide the wall.
    pitch = height * 16 / 140

    def decode(cx):
        passages = set()
        for x in range(W):
            for y in range(H):
                for dx, dy in ((1, 0), (0, 1)):
                    if x + dx >= W or y + dy >= H:
                        continue
                    u = cx + pitch * (x - 3 + dx / 2)
                    v = height / 2 - pitch * (y - 2 + dy / 2)
                    samples = [
                        rgb[int(v + offset * dx * pitch), int(u + offset * dy * pitch)]
                        for offset in (-0.32, -0.28, 0.28, 0.32)
                    ]
                    if np.median(samples) > 135:
                        passages.add(((x, y), (x + dx, y + dy)))
        return frozenset(passages)

    return Layout(decode(width / 2 - pitch * 7.5), decode(width / 2 + pitch * 7.5))
