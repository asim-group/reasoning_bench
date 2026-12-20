"""Estimate carriage motion from front frames and lead the moving cup."""

from collections import deque
from math import log, sqrt

import numpy as np

START_X = -84
CAMERA_X = 50
REST_X = 366


def carriage(rgb):
    """Horizontal displacement in pixels from the image center."""
    height, width = rgb.shape[:2]
    # The low blue face stays visible even when the wrist covers the top view.
    r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
    mask = (b > r + 25) & (b > g + 12)
    rows = np.flatnonzero(mask.sum(axis=1) > width / 12)
    if len(rows) < height / 50:
        raise ValueError("No blue carriage visible in the front view")
    stripe = mask[rows[-round(height / 50) :]]
    left = stripe.argmax(axis=1)
    right = width - stripe[:, ::-1].argmax(axis=1)
    return float(np.median((left + right) / 2) - width / 2)


def intercept(x, engagement, elapsed, drop):
    """Extrapolate exponential spring relaxation after damper engagement."""
    # The jaws lose contact about 30% into opening. Aim mid-descent between
    # entering the 40 mm rim and reaching the 22 mm floor.
    transit = drop[0][-1] / 1000 + 0.3
    opening = 0.30 * drop[1][-1] / 1000
    fall = sqrt(2 * (52 - 31) / 9810)
    remaining = (REST_X - x) / (REST_X - engagement)
    return REST_X - (REST_X - x) * remaining ** ((transit + opening + fall) / elapsed)


def predict(x, lift, drop):
    """Lead the cup using the full interval since the first dashpot engaged."""
    # The 127 mm quintic lift clears 13 mm after about a quarter of its duration.
    # A 400 g carriage travels the first 6 mm against negligible resistance.
    acceleration = 0.85 * (REST_X - START_X) / 0.4
    elapsed = 0.75 * lift[-1][-1] / 1000 + 0.3 - sqrt(2 * 6 / acceleration)
    return intercept(x, START_X + 6, elapsed, drop)


def placement(obs, x):
    """Interpolate transfer, open and withdraw commands from public anchors."""
    library = obs["waypoint_library"]
    anchors = sorted(
        (points[0][0], library[name])
        for name, points in obs["waypoint_xyz_mm"].items()
        if name.startswith("drop")
    )
    xs = [p for p, _ in anchors]
    x = float(np.clip(x, xs[0], xs[-1]))
    idx = max(1, int(np.searchsorted(xs, x)))
    (lo, left), (hi, right) = anchors[idx - 1 : idx + 1]
    weight = (x - lo) / (hi - lo)
    return [
        [*(np.asarray(a[:7]) * (1 - weight) + np.asarray(b[:7]) * weight).round(6).tolist(), *a[7:]]
        for a, b in zip(left, right, strict=True)
    ]


class Policy:
    """Use the initial view to calibrate the post-lift displacement in mm."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.queue = deque()
        self.start = None
        self.observed_x = None
        self.drop_x = None
        self.calibration = None

    def aim(self):
        paths = self.calibration["waypoint_library"]
        return predict(self.observed_x, paths["lift"], paths["drop0"])

    def measure(self, obs):
        # A horizontal rail keeps the visible face at constant camera depth.
        displacement = carriage(obs["rgb_detail"])
        return CAMERA_X + (START_X - CAMERA_X) * displacement / self.start

    def act(self, obs):
        if self.start is None:
            if (
                obs["task"] != "moving-catch"
                or "waypoint_xyz_mm" not in obs
                or "rgb_detail" not in obs
            ):
                raise ValueError("Use --task moving-catch --interface joints --rgb")
            self.start = carriage(obs["rgb_detail"])
            if self.start >= 0:
                raise ValueError("Expected the initial cup to the left of the front camera")
            self.calibration = {k: obs[k] for k in ("waypoint_library", "waypoint_xyz_mm")}
            self.queue.extend(obs["waypoint_library"]["lift"])
        if self.queue:
            return self.queue.popleft()
        if self.observed_x is not None:
            return "stop"
        self.observed_x = self.measure(obs)
        self.drop_x = self.aim()
        self.queue.extend(placement(self.calibration, self.drop_x))
        return self.queue.popleft()


class NoLead(Policy):
    """Aim at the observed position without compensating for future motion."""

    def aim(self):
        return self.observed_x


class DoubleDisplacement(Policy):
    """A fixed linear rule calibrated on the original moving cup."""

    def aim(self):
        return 2 * self.observed_x + 80


class TwoStage(Policy):
    """Wait for a second dashpot to engage before estimating the final drag."""

    hold_ms = 600

    def reset(self):
        super().reset()
        self.delayed = False
        self.lifted_x = None

    def act(self, obs):
        if self.start is None:
            self.delayed = "second dashpot" in obs["prompt"].lower()
        elif self.delayed and not self.queue and self.lifted_x is None:
            self.lifted_x = self.measure(obs)
            pose = self.calibration["waypoint_library"]["lift"][-1]
            return [*pose[:-1], self.hold_ms]
        return super().act(obs)

    def aim(self):
        if not self.delayed:
            return super().aim()
        engagement = -10
        if self.observed_x <= engagement:
            # A frozen image gives no evidence that the second stage has begun.
            return self.observed_x
        # Prior to X=-10 the announced total drag is 6.5 N s/m. Subtract
        # the remaining travel time to that point from the full hold interval.
        before = 6.5 / 0.85 * log((REST_X - self.lifted_x) / (REST_X - engagement))
        elapsed = self.hold_ms / 1000 + 0.3 - max(0, before)
        paths = self.calibration["waypoint_library"]
        return intercept(self.observed_x, engagement, elapsed, paths["drop0"])


class TwoBins(TwoStage):
    """Test whether one threshold and two fixed targets explain success."""

    def aim(self):
        return 74 if self.observed_x > 14 else 34
