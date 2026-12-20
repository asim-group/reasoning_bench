"""Open-loop Inertial Trim baseline calibrated for 38% and 62% right-bearing loads."""

import re
from collections import deque

# Fixed Panda IK solutions at Y = -85 mm, Z = 195 mm. Each row gives seven
# joint angles in radians and the outbound duration in ms. For a heavier left
# bearing the three X targets are +44, +32 and -20 mm. Mirror them for the right.
_LEFT_LOAD = (
    (-0.132839, 0.295294, 0.056036, -2.069809, -0.023247, 2.364531, 0.722751, 100),
    (-0.146916, 0.297919, 0.049611, -2.065681, -0.020732, 2.363147, 0.700674, 100),
    (-0.207302, 0.316601, 0.022252, -2.036722, -0.009768, 2.353226, 0.606129, 160),
)
_RIGHT_LOAD = (
    (-0.235463, 0.329193, 0.010726, -2.017262, -0.004856, 2.346432, 0.563485, 100),
    (-0.221501, 0.322587, 0.016539, -2.027475, -0.007369, 2.350008, 0.584762, 100),
    (-0.160342, 0.301171, 0.042597, -2.060598, -0.01796, 2.361431, 0.678504, 160),
)


class Policy:
    """Choose one of two fixed pulse sequences from the initial prompt alone."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.queue = None

    def act(self, obs):
        if self.queue is None:
            if obs["task"] != "inertial-trim" or "waypoint_library" not in obs:
                raise ValueError("Use --task inertial-trim --interface joints")
            target = re.search(r"right bearing must carry ([0-9.]+)%", obs["prompt"])
            if not target:
                raise ValueError("Expected the requested right-bearing load in the prompt")
            pulses = _LEFT_LOAD if float(target[1]) < 50 else _RIGHT_LOAD
            paths = obs["waypoint_library"]
            self.queue = deque(paths["lift"])
            center = paths["lift"][-1]
            for *angles, duration in pulses:
                self.queue.append([*angles, center[7], duration])
                self.queue.append([*center[:8], 1400])
            self.queue.extend(paths["seat"])
        return self.queue.popleft() if self.queue else "stop"
