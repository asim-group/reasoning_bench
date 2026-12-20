"""Route a captive flange using the initial front view and public joint anchors."""

import re
from collections import deque
from itertools import product
from math import radians, tan

import numpy as np


def locate_gates(rgb, spacing=54, passage_y=66):
    """Estimate the raised side (−1 left, +1 right) and midpoint in mm."""
    height, width = rgb.shape[:2]
    # Project onto the cross passage using the public front camera pose.
    focal = height / (2 * tan(radians(12)))
    scale = focal / (520 + passage_y)
    radius = max(1, round(1.5 * scale))

    def stripe(x, high, low):
        center = round(width / 2 + x * scale)
        top = round(height / 2 + (40 - high) * scale)
        bottom = round(height / 2 + (40 - low) * scale)
        return np.median(rgb[top:bottom, center - radius : center + radius], axis=1)

    # The key may hide the inner obstacle. Find the outer one in a band
    # either below the hanging gate or above the floor obstacle. Its face
    # must contrast with the background on both sides of the 8 mm post.
    half = spacing / 2
    offsets = np.arange(half + 1)
    candidates = []
    for side in (-1, 1):
        for raised, high, low in ((side, 25, 10), (-side, 66, 51)):
            scores = []
            for x in side * (half + offsets):
                face = stripe(x, high, low)
                scores.append(
                    min(np.abs(face - stripe(x + step, high, low)).mean() for step in (-8, 8))
                )
            candidates.append((max(scores), raised, side, np.square(scores)))

    contrast, raised, side, weights = max(candidates, key=lambda row: row[0])
    if contrast < 3:
        raise ValueError("The obstacle is ambiguous in the front view")
    # Refine the estimate at the outside vertical edge of the near face.
    # This face is 28 mm closer than the cross passage. Its outer edge
    # is 4 mm beyond the post center regardless of which gate is raised.
    face_scale = focal / (520 + passage_y - 28)
    outer = half + np.average(offsets, weights=weights) + 4
    edge = round(width / 2 + side * outer * face_scale)
    search = round(4 * scale)
    high, low = (25, 10) if side == raised else (65, 50)
    top = round(height / 2 + (40 - high) * scale)
    bottom = round(height / 2 + (40 - low) * scale)
    patch = rgb[top:bottom, edge - search : edge + search + 1].astype(float)
    gradient = np.abs(np.diff(patch, axis=1)).mean(axis=(0, 2))
    pixel = edge - search + 1 + np.argmax(gradient)
    midpoint = (pixel - width / 2) / face_scale - side * (half + 4)
    return raised, float(midpoint)


def raised_gate(rgb):
    return locate_gates(rgb)[0]


def _coordinates(prompt):
    point = r"\((-?\d+),(-?\d+)\)"
    match = re.search(rf"Entry {point}, bends {point} and {point}, finish {point}", prompt)
    if not match:
        raise ValueError("Expected the entry, two bends and finish in the task prompt")
    values = list(map(int, match.groups()))
    return tuple(zip(values[::2], values[1::2], strict=True))


def _weights(axis, value):
    high_index = min(len(axis) - 1, max(1, int(np.searchsorted(axis, value))))
    left, right = axis[high_index - 1 : high_index + 1]
    weight = (value - left) / (right - left)
    return ((left, 1 - weight), (right, weight))


def route(obs, raised_side, midpoint=0):
    """Trilinearly interpolate the public calibration grid in joint space."""
    paths = obs["waypoint_library"]
    grid = {
        tuple(points[0]): np.asarray(paths[name][0][:7])
        for name, points in obs["waypoint_xyz_mm"].items()
        if len(points) == 1
    }
    axes = [sorted({point[k] for point in grid}) for k in range(3)]

    def move(point, z, ms, gap=34):
        weights = [_weights(axis, v) for axis, v in zip(axes, (*point, z), strict=True)]
        q = np.zeros(7)
        for (x, a), (y, b), (h, c) in product(*weights):
            q += a * b * c * grid[x, y, h]
        return [*q.round(6).tolist(), gap, ms]

    entry, first, second, finish = _coordinates(obs["prompt"])
    mid = (midpoint, first[1])
    # Flange Z is 102 mm below the grip. It clears the floor obstacle at
    # Z=59 mm and passes under the hanging obstacle at Z=18 mm.
    before, after = (161, 120) if raised_side * first[0] > 0 else (120, 161)
    if raised_side == 0:
        # A fixed 38 mm flange center passes both gates on the easiest level.
        before = after = 140
    return [
        *paths["lift"],
        move(entry, 212, 1250),
        move(entry, before, 1000),
        move(first, before, 960),
        move(mid, before, 900),
        move(mid, after, 700),
        move(second, after, 900),
        move(finish, after, 960),
        move(finish, 115.8, 820),
        move(finish, 115.8, 320, 68),
        move(finish, 212, 1150, 68),
    ]


class Policy:
    """Read the gate layout from the initial front frame and execute one route."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.queue = None
        self.raised_side = None
        self.midpoint = 0.0

    def choose_side(self, obs):
        if "rgb_detail" not in obs:
            raise ValueError("Keyhole Track needs --rgb for the front view")
        spacing = re.search(r"(\d+) mm apart", obs["prompt"])
        _, first, _, _ = _coordinates(obs["prompt"])
        side, midpoint = locate_gates(
            obs["rgb_detail"], int(spacing[1]) if spacing else 54, first[1]
        )
        if spacing:
            self.midpoint = midpoint
        return side

    def act(self, obs):
        if self.queue is None:
            if obs["task"] != "keyhole-track" or "waypoint_xyz_mm" not in obs:
                raise ValueError("Use --task keyhole-track --interface joints")
            self.raised_side = self.choose_side(obs)
            self.queue = deque(route(obs, self.raised_side, self.midpoint))
        return self.queue.popleft() if self.queue else "stop"


class FixedHeight(Policy):
    """Blind baseline that crosses both obstacles at one intermediate height."""

    def choose_side(self, obs):
        return 0


class FixedCenter(Policy):
    """Read gate order from RGB and always change height at X=0."""

    def choose_side(self, obs):
        side = super().choose_side(obs)
        self.midpoint = 0.0
        return side


class TouchProbe:
    """Test the first gate by touch on the fixed 54 mm calibration layouts."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.queue = None
        self.imbalance = None

    def act(self, obs):
        if self.queue is None:
            if obs["task"] != "keyhole-track" or "waypoint_xyz_mm" not in obs:
                raise ValueError("Use --task keyhole-track --interface joints")
            start = _coordinates(obs["prompt"])[0][0]
            side = 1 if start > 0 else -1
            self.low = route(obs, -side)
            self.high = route(obs, side)
            self.queue = deque(self.low[:8])
            # Approach the near face with the foot low. A fixed endpoint
            # only probes the intended surface on the original gate spacing.
            bank, middle = (np.array(p[:7]) for p in self.low[7:9])
            q = middle + (bank - middle) * (46.5 / abs(start))
            self.queue.append([*q.round(6).tolist(), 34, 500])
        if self.queue:
            return self.queue.popleft()
        if self.imbalance is not None:
            return "stop"
        left, right = obs["pad_history"][-1]["normal_n"]
        self.imbalance = abs(left - right)
        if self.imbalance > 0.1:
            self.queue.append(self.low[7])
            self.queue.extend(self.high[7:])
        else:
            self.queue.extend(self.low[8:])
        return self.queue.popleft()
