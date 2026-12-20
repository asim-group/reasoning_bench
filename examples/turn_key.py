"""Measure the offset key and two gates after pickup, then plan a quarter turn.

Uses the benchmark's calibrated oblique and front views and the initial public
joint grid. Both views come from one observation after five lift actions.
"""

from collections import deque
from itertools import product
from math import pi, radians, tan
from pathlib import Path
from runpy import run_path

import numpy as np

# The CLI can load this policy by path from outside the repository.
_track = run_path(str(Path(__file__).with_name("keyhole_track.py")))
_coordinates = _track["_coordinates"]
_weights = _track["_weights"]


def eccentricity(rgb_side):
    """Match the two possible projections of the leftmost vertical brass edge."""
    h, w = rgb_side.shape[:2]
    right = np.array([0.60, 0.80, 0.0])
    up = np.array([-0.26, 0.195, 0.946])
    up /= np.linalg.norm(up)
    forward = np.cross(up, right)
    focal = h / (2 * tan(radians(19)))

    def contrast(e):
        # The fifth command lifts the grip to 212 mm. The flange is 102 mm below it.
        edge = np.array([-18, -105 - 12 + e, 110]) - [498, -336, 270]
        scale = focal / (forward @ edge)
        x = round(w / 2 + scale * (right @ edge))
        y = round(h / 2 - scale * (up @ edge))
        radius = max(2, round(2.5 * scale))
        patch = rgb_side[y - radius : y + radius, max(0, x - radius) : x + radius, :3]
        # Normalize chromaticity to tolerate the different studio lighting.
        color = patch / np.maximum(patch.sum(axis=2, keepdims=True), 1)
        return np.abs(color[:, 2:] - color[:, :-2]).mean(axis=(0, 2)).max()

    scores = [contrast(e) for e in (-5, 5)]
    if max(scores) < 0.01:
        raise ValueError("No visible flange edge at the calibrated lift position")
    return (-5, 5)[int(np.argmax(scores))]


def gates(rgb_detail, bend):
    """Locate both outer edges jointly so a background edge cannot decide alone."""
    h, w = rgb_detail.shape[:2]
    scale = h / (2 * tan(radians(12)) * (520 + bend - 28))
    profiles = []
    # The low band sees the sill and the high band sees the header.
    for high, low in ((24, 12), (62, 52)):
        top = round(h / 2 + (40 - high) * scale)
        bottom = round(h / 2 + (40 - low) * scale)
        band = rgb_detail[top:bottom, :, :3].astype(float)
        gradient = np.abs(np.diff(band, axis=1)).mean(axis=(0, 2))
        profiles.append(np.convolve(gradient, [0.25, 0.5, 0.25], mode="same"))

    # Search placements straddling the zero marker. The gates are 36 mm
    # apart and 8 mm thick, so the outside edges are midpoint +/-22 mm.
    offsets = np.arange(-180, 181) / 10
    candidates = []
    for raised in (-1, 1):
        score = np.ones_like(offsets)
        for side in (-1, 1):
            edge = w / 2 + scale * (offsets + side * 22)
            band = profiles[0 if side == raised else 1]
            score *= np.interp(edge, np.arange(1, w), band)
        candidates.append((score.max(), raised, float(offsets[score.argmax()])))
    contrast, raised, midpoint = max(candidates)
    if contrast < 1:
        raise ValueError("The pair of gate edges is ambiguous in the front view")
    return raised, midpoint


def readings(obs):
    """Read only the post-lift images and public cross-passage coordinate."""
    if "rgb_side" not in obs or "rgb_detail" not in obs:
        raise ValueError("Use --rgb to inspect the lifted key and the front clearance")
    bend = _coordinates(obs["prompt"])[1][1]
    return eccentricity(obs["rgb_side"]), *gates(obs["rgb_detail"], bend)


def plan(initial_obs, eccentricity, raised_side, midpoint, *, turn=True):
    """Return all 17 joint commands. Set turn=False for the no-yaw control."""
    paths = initial_obs["waypoint_library"]
    grid = {
        tuple(points[0]): np.asarray(paths[name][0][:7])
        for name, points in initial_obs["waypoint_xyz_mm"].items()
        if len(points) == 1
    }
    axes = [sorted({point[k] for point in grid}) for k in range(3)]

    def move(point, z, ms, gap=34, rotated=False):
        weights = [_weights(axis, v) for axis, v in zip(axes, (*point, z), strict=True)]
        q = np.zeros(7)
        for (x, a), (y, b), (h, c) in product(*weights):
            q += a * b * c * grid[x, y, h]
        if turn and rotated:
            q[6] -= pi / 2  # The downward-facing wrist turns CCW around world Z.
        return [*q.round(6).tolist(), gap, ms]

    entry, first, second, finish = _coordinates(initial_obs["prompt"])
    before, after = (161, 120) if raised_side * first[0] > 0 else (120, 161)
    # Center the flange over the entrance. After rotation local +Y maps
    # to world -X, so the stem needs the opposite correction at the gates.
    entry = (entry[0], entry[1] - eccentricity)
    center = (midpoint + (eccentricity if turn else 0), first[1])
    return [
        *paths["lift"],
        move(entry, 212, 1250),
        move(entry, before, 1000),
        move(first, before, 960),
        move(first, before, 1300, rotated=True),
        move(center, before, 900, rotated=True),
        move(center, after, 700, rotated=True),
        move(second, after, 900, rotated=True),
        move(second, after, 1300),
        move(finish, after, 960),
        move(finish, 115.8, 820),
        move(finish, 115.8, 320, 68),
        move(finish, 212, 1150, 68),
    ]


class Policy:
    """Pick up the key before inspecting the flange and front clearance."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.queue = deque()
        self.options = None
        self.eccentricity = self.raised_side = self.midpoint = None

    def act(self, obs):
        if self.options is None:
            if "36 x 24 x 10" not in obs["prompt"] or "waypoint_xyz_mm" not in obs:
                raise ValueError("Use the offset key with --interface joints --rgb")
            self.options = {k: obs[k] for k in ("waypoint_library", "waypoint_xyz_mm", "prompt")}
            self.queue.extend(self.options["waypoint_library"]["lift"])
        elif not self.queue and self.eccentricity is None:
            self.eccentricity, self.raised_side, self.midpoint = readings(obs)
            commands = plan(self.options, self.eccentricity, self.raised_side, self.midpoint)
            self.queue.extend(commands[len(self.options["waypoint_library"]["lift"]) :])
        return self.queue.popleft() if self.queue else "stop"
