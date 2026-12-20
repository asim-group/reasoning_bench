"""Quasi-static load estimator using only the public IK-assisted joint interface."""

import re
from collections import deque


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pending = deque()
        self.paths = None
        self.placed = False

    def act(self, obs):
        if self.paths is None:
            if obs["task"] != "ballast-bridge" or "waypoint_library" not in obs:
                raise ValueError("Use --task ballast-bridge --interface joints")
            self.paths = obs["waypoint_library"]
            self.pending.extend(self.paths["lift_beam"])
            # The two painted sites bracket the pedestal symmetrically.
            sites = re.search(r"Center the pier at \((-?\d+), -?\d+\) or \((-?\d+),", obs["prompt"])
            self.pivot = (int(sites[1]) + int(sites[2])) / 2
        if self.pending:
            return self.pending.popleft()
        if self.placed:
            return "stop"

        pad = obs["pad_history"][-1]
        weight = sum(pad["downward_n"])
        if weight <= 0:
            return "stop"
        # A downward force at positive X exerts positive moment about world Y.
        center = obs["tip_mm"][0] + 1000 * pad["moment_y_nm"] / weight
        support = "place_left" if center < self.pivot else "place_right"
        for path in ("replace_beam", "lift_pier", support, "lift_beam", "span"):
            self.pending.extend(self.paths[path])
        self.placed = True
        return self.pending.popleft()
