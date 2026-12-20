"""Use the lift wrench and a point-support model to place the movable pier."""

import math
import re
from collections import deque


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.paths = None
        self.queue = deque()
        self.choice = None

    def distance(self, reading, fraction):
        # A downward force at positive X exerts positive moment about world Y.
        weight = sum(reading["downward_n"])
        if weight <= 0:
            return None
        return 1000 * reading["moment_y_nm"] / (weight * fraction)

    def act(self, obs):
        if self.paths is None:
            if obs["task"] != "load-share" or "waypoint_xyz_mm" not in obs:
                raise ValueError("Use --task load-share --interface joints")
            self.paths = obs["waypoint_library"]
            points = obs["waypoint_xyz_mm"]
            self.left = points["place_left"][0][0]
            self.right = points["place_right"][0][0]
            self.center = points["span"][0][0]
            self.fraction = float(re.search(r"carry ([0-9.]+)%", obs["prompt"])[1]) / 100
            self.queue.extend(self.paths["lift_beam"])
        if self.queue:
            return self.queue.popleft()
        if self.choice is not None:
            return "stop"
        self.choice = self.distance(obs["pad_history"][-1], self.fraction)
        if self.choice is None:
            return "stop"

        # Approximate intermediate arm poses by linear interpolation or
        # short extrapolation from two public calibration paths.
        ratio = (self.center + self.choice - self.left) / (self.right - self.left)
        for key in ("replace_beam", "lift_pier"):
            self.queue.extend(self.paths[key])
        for a, b in zip(self.paths["place_left"], self.paths["place_right"], strict=True):
            angles = [round(x + ratio * (y - x), 6) for x, y in zip(a[:7], b[:7], strict=True)]
            self.queue.append([*angles, *a[7:]])
        for key in ("lift_beam", "span"):
            self.queue.extend(self.paths[key])
        return self.queue.popleft()


class FixedSpan(Policy):
    """Keep the lift and side decision, then use an unchanged calibration pose."""

    def distance(self, reading, fraction):
        return math.copysign(73, reading["moment_y_nm"])


class WeightThreshold(Policy):
    """Use a two-bin rule that worked on the original calibration distribution."""

    def distance(self, reading, fraction):
        span = 60 if sum(reading["downward_n"]) > 2.75 else 86
        return math.copysign(span, reading["moment_y_nm"])
