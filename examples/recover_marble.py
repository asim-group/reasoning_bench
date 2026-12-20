"""Experimental, camera-only exit recovery for a short two-cell Runoff cover.

All ordinary actions come from the frozen Runoff example. This controller
consults only RGB, measured tray pose and grasp status. All coordinates
refer to the grid inferred from the public reset image.
"""

from itertools import pairwise

import numpy as np

from examples.runoff_marble import Policy as Frozen
from examples.runoff_marble import separate
from examples.see_marble import CELL, search

LEVEL = [1.0, 1.0, 0.42, 0.42, 0.0]


class Policy(Frozen):
    threshold = 40
    max_retreats = 3

    def reset(self):
        super().reset()
        self.events = []
        self.mode = "normal"
        self.crossing = None
        self.visible = None
        self.clock = self.retreats = 0
        self.prefer = None

    def route(self, start):
        # Try the last traversable entrance first, permitting a blind lateral
        # crossing to the second covered cell. Keep the original planner as backup.
        if self.prefer is not None and len(self.covers) == 2:
            a, b = sorted(self.covers)
            if a in self.graph and b in self.graph and self.prefer in self.graph[start]:
                graph = self.graph | {
                    a: [*self.graph[a], b],
                    b: [*self.graph[b], a],
                    start: [self.prefer],
                }
                path = search(graph, self.covers, start)
                if path:
                    return path
        return super().route(start)

    def plan_detour(self, current):
        entry, first, last, out = self.crossing
        if current == out:
            return self.replan(current, True)
        if out not in self.graph[last]:
            return False
        self.graph[last].remove(out)
        self.graph[out].remove(last)
        self.prefer = first if current == entry else None
        try:
            ok = self.replan(current, True)
        finally:
            self.prefer = None
        if not ok:
            # The first crossing may simply have been misaligned.
            # Reinstate this connection for a bounded retry if it is the only one.
            self.graph[last].append(out)
            self.graph[out].append(last)
            ok = self.replan(current, True)
        return ok

    def remember_crossing(self):
        if self.visible is None or len(self.covers) != 2:
            return
        for i, (entry, first) in enumerate(pairwise(self.path)):
            if entry in self.covers or first not in self.covers:
                continue
            if np.linalg.norm(np.asarray(entry) - self.visible) > 0.7:
                continue
            for last, out in pairwise(self.path[i + 1 :]):
                if last in self.covers and out not in self.covers:
                    self.crossing = (entry, first, last, out)
                    return

    def retreat(self, obs):
        roll, pitch = obs["proprio"][3:5]
        tilt = np.array([pitch, -roll])
        reading = self.observe(separate(obs["rgb"])[0], tilt)
        self.clock += 1
        entry, first, _, _ = self.crossing
        pull = np.subtract(entry, first)
        if reading is not None and self.fraction >= 0.00082:
            self.events.append(["seen", self.clock, (reading * 1000).round(1).tolist()])
            self.mode = "normal"
            current = tuple(np.rint(reading / CELL + 2.5).astype(int))
            if current not in self.graph or current in self.covers or not self.plan_detour(current):
                return "stop"
            self.replans += 1
            self.position = reading
            self.missing = 1
            # Reacquisition gives a position but no finite-difference velocity.
            self.velocity = pull * 0.09
            self.accel = tilt * 7
            self.crossing = self.visible = None
            return super().act(obs)
        if self.clock > 45:
            return "stop"
        if self.clock <= 3:
            return LEVEL.copy()
        x, y = pull * 0.18
        return [1.0, 1.0, 0.42 - 0.445 * x, 0.42 + 0.445 * x, -y]

    def act(self, obs):
        if self.mode == "back":
            return self.retreat(obs)
        action = super().act(obs)
        if self.position is None:
            return action
        if self.missing == 0:
            self.visible = self.position / CELL + 2.5
            self.crossing = None
        elif self.missing == 1:
            self.remember_crossing()
        elif self.missing == self.threshold and self.crossing and self.retreats < self.max_retreats:
            self.mode = "back"
            self.clock = 0
            self.retreats += 1
            self.events.append(["back", self.crossing])
            return LEVEL.copy()
        return action
