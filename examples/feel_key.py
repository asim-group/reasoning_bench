"""Probe the enclosed Keyhole Track with an offset flange and two fingertip pads.

The actor uses one post-lift oblique frame and a single pair of measured
contact forces. All motor vectors come from the initial public calibration grid.
"""

from collections import deque
from itertools import product
from pathlib import Path
from runpy import run_path

import numpy as np

_turn = run_path(str(Path(__file__).with_name("turn_key.py")))
_coordinates = _turn["_coordinates"]
_weights = _turn["_weights"]
eccentricity = _turn["eccentricity"]
plan = _turn["plan"]


def probe_command(options, *, depth_mm=0.15):
    """Approach the first obstacle before turning, with the flange held low."""
    bank, bend = _coordinates(options["prompt"])[1]
    side = 1 if bank > 0 else -1
    # Gate center +/-18, half thickness 4, unturned flange half length 18.
    # Aim depth_mm past first contact. The two halves of the joint grid have
    # different X interpolation biases measured on free-space approaches.
    bias = 0.18 if side > 0 else 0.35
    x = side * (18 + 4 + 18 - depth_mm) - bias
    paths = options["waypoint_library"]
    grid = {
        tuple(points[0]): np.asarray(paths[name][0][:7])
        for name, points in options["waypoint_xyz_mm"].items()
        if len(points) == 1
    }
    axes = [sorted({point[k] for point in grid}) for k in range(3)]
    weights = [_weights(axis, v) for axis, v in zip(axes, (x, bend, 120), strict=True)]
    q = np.zeros(7)
    for (u, a), (v, b), (z, c) in product(*weights):
        q += a * b * c * grid[u, v, z]
    return [*q.round(6).tolist(), 34, 650]


class Policy:
    """Inspect on command five, feel the first gate on nine, then cross both."""

    inspect = staticmethod(eccentricity)
    entry_correction_mm = 0.0
    probe_depth_mm = 0.15

    def __init__(self):
        self.reset()

    def reset(self):
        self.queue = deque()
        self.options = self.eccentricity = self.probe = None
        self.entry_side = self.raised_side = self.imbalance = None

    def choose_side(self, obs):
        """A low flange meets a floor obstacle and clears a hanging one."""
        left, right = obs["pad_history"][-1]["normal_n"]
        self.imbalance = abs(left - right)
        return self.entry_side if self.imbalance > 0.1 else -self.entry_side

    def act(self, obs):
        if self.options is None:
            if "waypoint_xyz_mm" not in obs or "36 x 24 x 10" not in obs["prompt"]:
                raise ValueError(
                    "Use the enclosed offset key with --interface joints --camera-only"
                )
            self.options = {k: obs[k] for k in ("waypoint_library", "waypoint_xyz_mm", "prompt")}
            self.entry_side = 1 if _coordinates(obs["prompt"])[0][0] > 0 else -1
            self.queue.extend(self.options["waypoint_library"]["lift"])
        elif not self.queue and self.eccentricity is None:
            if "rgb_side" not in obs:
                raise ValueError("Use --camera-only to inspect the lifted flange")
            self.eccentricity = self.inspect(obs["rgb_side"])
            # Only the entry prefix uses the Y calibration. The later
            # quarter turn uses the physical offset measured in the photo.
            low = plan(
                self.options, self.eccentricity - self.entry_correction_mm, -self.entry_side, 0
            )
            self.probe = probe_command(self.options, depth_mm=self.probe_depth_mm)
            self.queue.extend(low[5:8])
            self.queue.append(self.probe)
            self.retreat = low[7]
        elif not self.queue and self.raised_side is None:
            self.raised_side = self.choose_side(obs)
            # Back out before changing height. For an overhead gate, hold
            # the low position for the same interval before turning the key.
            self.queue.append(self.retreat)
            route = plan(self.options, self.eccentricity, self.raised_side, 0)
            self.queue.extend(route[7:])
        return self.queue.popleft() if self.queue else "stop"


class Calibrated(Policy):
    """Use the shaft as a visual reference and compensate for interpolation drift.

    The corrections were fitted on the enclosed rig. They are intended for
    sensitivity tests on that rig, including a small camera translation.
    """

    # Interpolating the arm angles sweeps the flange toward the front lip
    # on descent. A slightly deeper probe increases the weaker pad signals.
    entry_correction_mm = 1.0
    probe_depth_mm = 0.23

    @staticmethod
    def inspect(rgb_side):
        """Compare brass centers in two bands at the public lift pose."""
        h, w = rgb_side.shape[:2]

        def brass_center(row):
            y = round(h * row / 512)
            r = max(1, round(h * 2 / 512))
            band = rgb_side[y - r : y + r + 1, round(w * 45 / 512) : round(w * 156 / 512), :3]
            red, green, blue = np.moveaxis(band.astype(float), -1, 0)
            brass = (red > 1.6 * blue) & (red > green) & (green > blue) & (red > 60)
            if brass.sum() < band.shape[0] * w * 5 / 512:
                raise ValueError("Missing brass edge in the side inspection image")
            return float(np.median(np.nonzero(brass)[1]))

        # A centered flange projects slightly to the right of the shaft
        # because of perspective (about two pixels at the 512 px calibration).
        delta = brass_center(225) - brass_center(195)
        return 5 if delta > 2 * w / 512 else -5


class IgnoreTouch(Policy):
    """Assume the first gate is overhead regardless of contact."""

    def choose_side(self, obs):
        return -self.entry_side


class ReversedTouch(Policy):
    """Apply the opposite gate-order interpretation to the same probe."""

    def choose_side(self, obs):
        return -super().choose_side(obs)
