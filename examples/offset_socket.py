"""Estimate pin displacement from two calibrated images and blend public motor paths."""

from collections import deque
from math import radians, tan

import numpy as np


def _bearing(rgb):
    """Horizontal ray through the brass silhouette at the inspection pose."""
    h, w, _ = rgb.shape
    # The inspection cameras look through the pin center, below the grip.
    band = rgb[h // 2 - h // 36 : h // 2 + h // 36].astype(float)
    r, g, b = np.moveaxis(band, -1, 0)
    brass = (r > b + 35) & (r > g + 12) & (g > b + 10)
    cols = np.flatnonzero(brass.mean(axis=0) > 0.5)
    if not w / 25 < len(cols) < w / 10 or cols[-1] - cols[0] > w / 10:
        raise ValueError("A single brass pin must be visible at inspection height")
    focal = h / (2 * tan(radians(11)))
    return (cols[0] + cols[-1] + 1 - w) / (2 * focal)


def locate(side, front):
    """Intersect the right and front camera rays in millimeters from the cradle."""
    a, b = _bearing(side), _bearing(front)
    # From the right, y = a*(540-x). From the front, x = b*(540+y).
    x = 540 * b * (1 + a) / (1 + a * b)
    return float(x), float(a * (540 - x))


def interpolate(paths, points, dx, dy):
    """Move the plate opposite the measured displacement in each axis."""
    center = points["place_1_1"][0]

    def blend(axis, delta, edge):
        fraction = min(1.0, abs(delta) / (points[edge][0][axis] - center[axis]))
        return [(1, 1 - fraction), (0 if delta > 0 else 2, fraction)]

    x = blend(0, dx, "place_2_1")
    y = blend(1, dy, "place_1_2")
    path = sum(wx * wy * np.asarray(paths[f"place_{i}_{j}"]) for i, wx in x for j, wy in y)
    path[:, 7:] = np.asarray(paths["place_1_1"])[:, 7:]
    return path.round(6).tolist()


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.queue = deque()
        self.lifted = False
        self.offset = None
        self.low_view = None

    def act(self, obs):
        if not self.lifted:
            if "rgb_detail" not in obs or "waypoint_xyz_mm" not in obs:
                raise ValueError("Use --task offset-socket --interface joints --rgb")
            self.lifted = True
            self.queue.extend(obs["waypoint_library"]["inspect"])
        if self.queue:
            return self.queue.popleft()
        if self.offset is not None:
            return "stop"
        if "inspect_high" in obs["waypoint_library"] and self.low_view is None:
            self.low_view = obs["rgb_side"].copy()
            return obs["waypoint_library"]["inspect_high"][0]
        side = self.low_view if self.low_view is not None else obs["rgb_side"]
        self.offset = locate(side, obs["rgb_detail"])
        self.queue.extend(
            interpolate(obs["waypoint_library"], obs["waypoint_xyz_mm"], *self.offset)
        )
        return self.queue.popleft()
