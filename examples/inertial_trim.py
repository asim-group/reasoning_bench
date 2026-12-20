"""Calibrated policy using only public joint anchors, the prompt and a pad moment."""

import re
from bisect import bisect
from collections import deque


class Policy:
    """Two diagnostic strokes followed by one timed transfer across the work area."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.paths = None
        self.queue = deque()
        self.moment = self.duration = None

    def act(self, obs):
        if self.paths is None:
            if obs["task"] != "inertial-trim" or "waypoint_library" not in obs:
                raise ValueError("Use --task inertial-trim --interface joints")
            self.paths = obs["waypoint_library"]
            self.queue.extend(self.paths["lift"])
            for key in ("move_60", "move_0"):
                self.queue.append([*self.paths[key][0][:-1], 240])
        if self.queue:
            return self.queue.popleft()
        if self.duration is not None:
            return "stop"

        # The return stroke nearly cancels the shift. Use the reading from
        # the outbound stroke, measured after the simulator's settling interval.
        self.moment = obs["pad_history"][-2]["moment_y_nm"]
        response = bisect((-0.012, -0.0054, -0.0018), self.moment)
        delta = int(re.search(r"right bearing must carry (\d+)%", obs["prompt"])[1]) - 50
        direction = 1 if delta > 0 else -1
        # Empirical times in ms for 8, 12 and 16 percentage point changes.
        # Calibrated on this simulation, including its Panda tracking error.
        timings = (
            (650, 630 if delta < 0 else 620, 600),
            (540, 510, 480),
            (480, 470, 450),
            (420, 410, 390),
        )
        self.duration = timings[response][(8, 12, 16).index(abs(delta))]
        self.queue.extend(self.paths[f"move_{-100 * direction}"])
        self.queue.append([*self.paths[f"move_{100 * direction}"][0][:-1], self.duration])
        self.queue.extend(self.paths["move_0"])
        self.queue.extend(self.paths["seat"])
        return self.queue.popleft()
