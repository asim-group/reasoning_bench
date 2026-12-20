"""Compare a motion estimate against a single-frame shortcut on Moving Catch."""

from collections import deque
from math import exp, log, sqrt
from pathlib import Path
from runpy import run_path

import numpy as np

# The CLI loads path.py:Policy from any working directory, outside a package.
_cup = run_path(str(Path(__file__).with_name("moving_catch.py")))
CAMERA_X = _cup["CAMERA_X"]
REST_X = _cup["REST_X"]
START_X = _cup["START_X"]
carriage = _cup["carriage"]
placement = _cup["placement"]


class _Catch:
    """Execute the public lift, pause for one more image, then commit to the drop."""

    hold_ms = 600

    def __init__(self, transfer_ms=None):
        self.transfer_ms = transfer_ms
        self.reset()

    def reset(self):
        self.queue = deque()
        self.options = None
        self.holding = False
        self.start = self.lifted_x = self.observed_x = self.drop_x = None
        self.first_drag = self.second_drag = None

    def act(self, obs):
        if self.options is None:
            if obs["task"] != "moving-catch" or "waypoint_xyz_mm" not in obs:
                raise ValueError("Use --task moving-catch --interface joints --rgb")
            self.options = {k: obs[k] for k in ("waypoint_library", "waypoint_xyz_mm")}
            self.queue.extend(self.options["waypoint_library"]["lift"])
        if self.queue:
            return self.queue.popleft()
        if self.drop_x is not None:
            return "stop"
        paths = self.options["waypoint_library"]
        if not self.holding:
            self.holding = True
            return [*paths["lift"][-1][:-1], self.hold_ms]
        duration = self.transfer_ms or max(2000, paths["drop0"][0][-1])
        self.drop_x, duration = self.target(obs["rgb_detail"], duration)
        path = placement(self.options, self.drop_x)
        path[0][-1] = duration
        self.queue.extend(path)
        return self.queue.popleft()

    def target(self, frame, duration):
        return self.aim(frame, duration), duration


class Policy(_Catch):
    """Infer drag on the two-cable rig from reset, lift and hold front images."""

    def measure(self, frame):
        return CAMERA_X + (START_X - CAMERA_X) * carriage(frame) / self.start

    def act(self, obs):
        if self.options is None:
            self.start = carriage(obs["rgb_detail"])
            if self.start >= 0:
                raise ValueError("Expected the initial cup left of the front camera")
        elif not self.queue and not self.holding:
            self.lifted_x = self.measure(obs["rgb_detail"])
        return super().act(obs)

    def aim(self, frame, duration):
        """Approximate each damped interval by exponential spring relaxation."""
        self.observed_x = self.measure(frame)
        paths = self.options["waypoint_library"]
        spring = 0.85
        first = START_X + 6
        second = -10
        # The quintic lift clears the latch about a quarter of the way up.
        # Remove the time to travel the first 6 mm before the first shoe.
        free = sqrt(2 * 6 * 0.4 / (spring * (REST_X - START_X)))
        lifted = 0.75 * paths["lift"][-1][-1] / 1000 + 0.3 - free
        held = self.hold_ms / 1000 + 0.3

        def distance(x, y):
            return log((REST_X - x) / (REST_X - y))

        def decay(value, low_drag, high_drag):
            # Bound noisy displacements using the two-cable rig's stated drag limits.
            return min(spring / low_drag, max(spring / high_drag, value))

        # If the second shoe is already moving at lift completion, the whole
        # hold measures its drag. Otherwise subtract the time to reach it.
        if self.lifted_x >= second:
            rate = decay(distance(self.lifted_x, self.observed_x) / held, 7.8, 19.5)
            before = lifted - distance(second, self.lifted_x) / rate
        else:
            initial_rate = decay(distance(first, self.lifted_x) / lifted, 2.6, 8)
            before = distance(first, second) / initial_rate
            rate = decay(distance(second, self.observed_x) / (held + lifted - before), 7.8, 19.5)
        self.first_drag = min(8, max(2.6, spring * before / distance(first, second)))
        self.second_drag = spring / rate

        # Include the 300 ms controller hold, partial jaw opening and free fall
        # to halfway between the rim and floor of the moving cup.
        opening = 0.30 * paths["drop0"][1][-1] / 1000
        travel = duration / 1000 + 0.3 + opening + sqrt(2 * (52 - 31) / 9810)
        return REST_X - (REST_X - self.observed_x) * exp(-rate * travel)


class Chute(Policy):
    """Time the drop at the fixed 74 mm port from two pre-shutter views."""

    def measure(self, frame):
        # The hood hides the leading edge. Estimate the face width before
        # occlusion, when the complete front runner is still in view.
        height, width = frame.shape[:2]
        r, g, b = np.moveaxis(frame.astype(float), -1, 0)
        blue = (b > r + 25) & (b > g + 12)
        rows = np.flatnonzero(blue.sum(axis=1) > width / 12)
        if len(rows) < height / 50:
            raise ValueError("No visible front runner")
        band = blue[rows[-round(height / 50) :]]
        left = float(np.median(band.argmax(axis=1))) - width / 2
        right = width / 2 - float(np.median(band[:, ::-1].argmax(axis=1)))
        if self.lifted_x is None:
            self.radius = (right - left) / 2
        center = left + self.radius if right - left < 1.9 * self.radius else carriage(frame)
        return CAMERA_X + (START_X - CAMERA_X) * center / self.start

    def target(self, frame, duration):
        # Estimate the second drag, then invert the exponential trajectory for
        # time to a fixed location instead of extrapolating a free drop point.
        self.aim(frame, duration)
        x = 74
        arrival = self.second_drag / 0.85 * log((REST_X - self.observed_x) / (REST_X - x))
        opening = 0.30 * self.options["waypoint_library"]["drop0"][1][-1] / 1000
        transfer = arrival - 0.3 - opening - sqrt(2 * (52 - 31) / 9810)
        return x, min(5000, max(100, 10 * round(100 * transfer)))


class LateAffine(_Catch):
    """Use only the held image. Fit on 512 px MuJoCo views and demonstration
    targets from seeds 48–55 with the original 900 ms transfer and 600 ms hold.
    """

    def __init__(self, transfer_ms=900):
        super().__init__(transfer_ms)

    def aim(self, frame, duration):
        offset_px = carriage(frame) * 512 / frame.shape[1]
        return 2.0574108349909532 * offset_px + 139.2736906654185
