"""Visual feedback for offset apertures on the SO-101 Runoff Marble Maze.

Run from the repository root with the simulation environment active.

    reasoning-bench run --task marble-maze --maze runoff --robot so101 \
        --camera-only --policy examples/runoff_marble.py:Policy

The planner uses the level reset RGB to infer walls, covers and red warning
frames. The inherited steering loop tracks the orange marble using live RGB,
measured tray motion and grasp status. Long covered stretches remain ambiguous.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import see_marble as visual
else:
    # The CLI loads path.py:Policy outside the examples package.
    visual = SimpleNamespace(**run_path(str(Path(__file__).with_name("see_marble.py"))))


def separate(rgb):
    """The orange enamel has more green than blue even in shadow."""
    green = rgb[:, :, 1].astype(np.int16)
    rims = visual.red(rgb) & (green - rgb[:, :, 2] < 20)
    clean = rgb.copy()
    clean[rims] = 170
    return clean, rims


def apertures(rgb, rims, span, cells):
    """An offset rim crosses the preceding turn. Only its far edge enters
    the central half of the aperture cell, leaving the turn's center clear.
    """
    center, frame = visual.screws(rgb)
    step = frame * (visual.CELL / span)
    radius = round(np.abs(step.diagonal()).mean() / 4)
    blocked = set()
    for cell in cells:
        x, y = np.rint(center + step @ (np.array(cell) - 2.5)).astype(int)
        if rims[y - radius : y + radius, x - radius : x + radius].mean() > 0.03:
            blocked.add(cell)
    return blocked


class Policy(visual.Policy):
    max_hidden_steps = 50

    def route(self, start):
        path = super().route(start)
        # When all safer approaches fail, try a single blind crossing.
        # Integrate measured tilt for at most 2.5 seconds before giving up.
        if path or len(self.covers) != 2 or not self.covers.issubset(self.graph):
            return path
        a, b = sorted(self.covers)
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return []
        graph = self.graph | {a: [*self.graph[a], b], b: [*self.graph[b], a]}
        return visual.search(graph, self.covers, start)

    def replan(self, start, retreat=False):
        if not super().replan(start, retreat):
            return False
        # Bleed off speed one cell before a turn that faces an opening.
        brakes = set()
        for a, b, c in zip(self.path, self.path[1:], self.path[2:]):
            beyond = (2 * b[0] - a[0], 2 * b[1] - a[1])
            if beyond in self.apertures and beyond != c:
                brakes.add(a)
        self.points = [p for p in self.path if p in self.points or (p in brakes and p != start)]
        return True

    def act(self, obs):
        if obs.get("rgb") is None:
            raise ValueError("This policy requires --camera-only with RGB")
        rgb, rims = separate(obs["rgb"])
        if self.path is None:
            graph, self.pits, self.covers, self.span = visual.floorplan(rgb)
            self.apertures = apertures(rgb, rims, self.span, graph)
            self.graph = {
                node: [n for n in edges if n not in self.apertures]
                for node, edges in graph.items()
                if node not in self.apertures
            }
            if not self.replan((0, 0)):
                return "stop"
        return super().act({"rgb": rgb, "proprio": obs["proprio"], "grasped": obs["grasped"]})
