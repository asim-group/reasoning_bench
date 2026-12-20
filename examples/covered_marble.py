"""Calibration study for the covered SO-101 precision Marble Maze.

Only reset/current RGB, grasp status and quantized tray measurements are read.
The planner assumes a visible lane beside the pit and a hidden zigzag to the
goal corridor. Its priors and effective per-axis deceleration were tuned after
inspecting public visible rollouts including seed 364. Variants are unknown.
Only the calibration pair was solved in the initial four-pair study.

Run from the repository root with the simulation environment active.

    reasoning-bench run --task marble-maze --maze precision --robot so101 \
        --camera-only --occlusion medium --seeds 364 --policy examples/covered_marble.py:Policy
    python -m tools.check_covered_marble --out runs/covered-study --seeds 364

The second command also tests reset-only estimation, action transfer and
the effect of swapping RGB across two identical action prefixes.
"""

from heapq import heappop, heappush
from pathlib import Path
from runpy import run_path

import numpy as np

if __package__:
    from examples.see_marble import Policy as VisualPolicy
else:
    # The benchmark CLI loads path.py:Policy outside the examples package.
    VisualPolicy = run_path(str(Path(__file__).with_name("see_marble.py")))["Policy"]


def components(graph, covers):
    visited = set()
    groups = []
    for p in sorted(graph.keys() - covers):
        if p in visited:
            continue
        group = {p}
        stack = [p]
        while stack:
            cell = stack.pop()
            for n in graph[cell]:
                if n not in group and n not in covers:
                    group.add(n)
                    stack.append(n)
        groups.append(group)
        visited |= group
    return groups


def connects(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def explore(graph, covers, pits, start):
    """Assume unobserved edges may be open, favoring accessible visible lanes."""
    for p in sorted(covers):
        for q in sorted(covers):
            if p not in graph or q not in graph:
                continue
            if q not in graph[p] and connects(p, q):
                graph[p].append(q)
    groups = components(graph, covers)
    candidates = [c for c in groups if (5, 5) not in c and (0, 0) not in c and len(c) > 1]
    # The visible component immediately before a pit is worth probing for a blind entrance.
    routes = []
    for c in candidates:
        exits = [p for p in sorted(c) if any(connects(p, pit) for pit in pits)]
        for source in sorted(c):
            for end in exits:
                if source != end:
                    routes.append([source, end])
    finish = next(group for group in groups if (5, 5) in group)
    corner = [
        p
        for p in sorted(finish)
        if p != (5, 5)
        and sum(q in finish for q in graph[p]) == 1
        and any(q in covers for q in graph[p])
    ]
    targets = (routes[0] if routes else []) + corner + [(5, 5)]
    result = [start]
    for goal in targets:
        # Prefer short crossings and turns under the cover if costs otherwise tie.
        queue = [(0, [result[-1]])]
        seen = set()
        while queue:
            cost, path = heappop(queue)
            cell = path[-1]
            if cell in seen:
                continue
            if cell == goal:
                break
            seen.add(cell)
            for nxt in graph[cell]:
                if nxt in seen or nxt in finish and nxt != goal and result[-1] not in finish:
                    continue
                turning = len(path) > 1 and path[-2][0] != nxt[0] and path[-2][1] != nxt[1]
                heappush(
                    queue,
                    (
                        cost + 1 + 40 * (nxt in covers) - 0.1 * (cell in covers and turning),
                        path + [nxt],
                    ),
                )
        if path[-1] != goal:
            return []
        result.extend(path[1:])
    return result


class Policy(VisualPolicy):
    """Probe putative entrances and estimate motion from tray tilt out of sight."""

    # Effective per-axis drag includes lag, quantization and optical errors.
    # These coefficients are not material friction measurements.
    drag_gain = np.array([0.011, 0.002])
    max_hidden_steps = 55

    def route(self, start):
        return explore(self.graph, self.covers, self.pits, start)


class OneFrame(Policy):
    """Use only the reset picture to plan and no later images to steer.

    This control retains the live lift, tilt and grasp measurements.
    """

    max_hidden_steps = 600

    def observe(self, rgb, tilt):
        if self.position is None:
            return super().observe(rgb, np.zeros(2))
        return None

    def act(self, obs):
        if self.path is None:
            self.initial_rgb = obs["rgb"].copy()
        return super().act(
            {"rgb": self.initial_rgb, "proprio": obs["proprio"], "grasped": obs["grasped"]}
        )
