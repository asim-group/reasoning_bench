"""Use the lid marks and two front photographs to time a drop at an unknown port."""

from math import exp, log, radians, sqrt, tan
from pathlib import Path
from runpy import run_path

import numpy as np

_Catch = run_path(str(Path(__file__).with_name("catch_history.py")))["_Catch"]


def port_center(rgb):
    """Back-project both dark alignment strokes on the horizontal lid."""
    h, w = rgb.shape[:2]
    focal = h / (2 * tan(radians(16)))
    gray = rgb.mean(axis=2)
    centers = []
    for y in (-99, -31):
        # 45-degree camera, optical center (50, -610, 610) mm, lid Z=49.
        depth = ((y + 610) + (610 - 49)) / sqrt(2)
        px = focal / depth
        row = round(h / 2 - (y + 49) * px / sqrt(2))
        cols = np.arange(round(w / 2 + 13 * px), round(w / 2 + 43 * px))
        profile = gray[row - 4 : row + 4, cols].mean(axis=0)
        contrast = np.median(profile) - profile
        weights = np.maximum(contrast - 0.1 * contrast.max(), 0)
        if weights.sum() < 10:
            raise ValueError("Missing alignment stroke")
        center = np.average(cols + 0.5, weights=weights)
        centers.append(50 + (center - w / 2) / px)
    return float(np.mean(centers))


def stripe(rgb):
    """Measure the bright center stripe relative to the front camera axis."""
    h, w = rgb.shape[:2]
    red, green, blue = np.moveaxis(rgb.astype(float), -1, 0)
    face = (blue > red + 25) & (blue > green + 12)
    rows = np.flatnonzero(face.sum(axis=1) > w / 12)
    if len(rows) < 7:
        raise ValueError("Front carriage runner is outside the measurement window")
    # The leading edge can be hidden behind the hood. Start at the trailing
    # edge and look for the stripe half a runner length to its right.
    bottom = rows[-1]
    left = np.median(face[bottom - 6 : bottom].argmax(axis=1))
    center = round(left + w * 0.079)
    cols = np.arange(center - 8, center + 9)
    if cols[0] < 0 or cols[-1] >= w:
        raise ValueError("Stripe outside front image")
    light = red[round(h * 0.549) : round(h * 0.561), cols].mean(axis=0)
    weights = np.maximum(light - np.median(light), 0)
    if weights.sum() < 10:
        raise ValueError("No visible center stripe")
    return float(np.average(cols + 0.5, weights=weights)) - w / 2


def _modes(distance, speed, mass, drag):
    slow = 1.7 / (drag + sqrt(drag**2 - 3.4 * mass))
    fast = drag / mass - slow
    amplitude = (fast * distance - speed) / (fast - slow)
    return slow, fast, amplitude, distance - amplitude


def _predict(first, second, port, *, resistance=False):
    """Spring relaxation in mm after each shoe joins the moving carriage."""
    # Cumulative slide resistance in mN divided by stiffness in N/m gives
    # the reduction in equilibrium position in millimetres.
    dry = (10, 12, 14) if resistance else (0, 0, 0)
    x0, x1, x2 = (366 - loss / 0.85 for loss in dry)
    free = sqrt(2 * 6 * 0.4 / (0.85 * (x0 + 84)))
    a, b, u, v = _modes(x1 + 78, (12 / free) * 0.4 / 0.48, 0.48, first)
    engagement = free + log(u / (x1 + 10)) / a
    c, d, p, q = _modes(x2 + 10, a * (x1 + 10) * 0.48 / 0.56, 0.56, second)

    def position(t):
        if t < engagement:
            return x1 - u * exp(-a * (t - free)) - v * exp(-b * (t - free))
        return x2 - p * exp(-c * (t - engagement)) - q * exp(-d * (t - engagement))

    return position(1.240), position(2.140), engagement + log(p / (x2 - port)) / c


def estimate(x1, x2, port, *, resistance=False):
    """Fit the initial drag to frame one for each candidate final drag."""
    low, high = 8.0, 17.0
    for _ in range(14):
        second = (low + high) / 2
        lo, hi = 5.0, 7.5
        for _ in range(14):
            first = (lo + hi) / 2
            early, late, arrival = _predict(first, second, port, resistance=resistance)
            if early > x1:
                lo = first
            else:
                hi = first
        if late > x2:
            low = second
        else:
            high = second
    return first, second, arrival


class Policy(_Catch):
    """Apply the public joint grid only after estimating location and time from RGB."""

    def act(self, obs):
        if self.options is None:
            self.resistance = "10 mN of dry sliding resistance" in obs["prompt"]
            self.port = port_center(obs["rgb"])
            self.start = stripe(obs["rgb_detail"])
        elif not self.queue and not self.holding:
            self.lifted_x = self.measure(obs["rgb_detail"])
        return super().act(obs)

    def measure(self, frame):
        return 50 - 134 * stripe(frame) / self.start

    def target(self, frame, duration):
        self.observed_x = self.measure(frame)
        self.first_drag, self.second_drag, arrival = estimate(
            self.lifted_x, self.observed_x, self.port, resistance=self.resistance
        )
        opening = 0.30 * self.options["waypoint_library"]["drop0"][1][-1] / 1000
        transit = arrival - 2.140 - 0.300 - opening - sqrt(2 * (52 - 31) / 9810)
        return self.port, min(5000, max(100, 10 * round(100 * transit)))
