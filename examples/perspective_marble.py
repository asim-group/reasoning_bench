"""Public RGB controller for the perspective Runoff camera and SO-101 servo track.

    reasoning-bench run --task marble-maze --maze runoff --robot so101 --track servo \
        --camera-only --camera perspective --seeds 0 --policy examples/perspective_marble.py:Policy

The visual estimator assumes the standard 640 × 640 framing and field of view,
tray dimensions and colors, and an uncovered 6 × 6 maze. Refit the tray pose
every frame and reuse the joint controller from servo_marble.
"""

from itertools import product
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import servo_marble as servo
else:
    servo = SimpleNamespace(**run_path(str(Path(__file__).with_name("servo_marble.py"))))

visual = servo.runoff.visual
CORNERS = np.array([[-113.5, 113.5], [113.5, 113.5], [-113.5, -113.5], [113.5, -113.5]])


def screws(rgb):
    """Locate brass caps surrounded by dark slate, rejecting yellow arm shells."""
    r, g, b = np.moveaxis(rgb[:, :, :3].astype(np.int16), -1, 0)
    slate = (r < 80) & (b > r + 12)
    brass = (r > 145) & (g > 88) & (r - b > 68) & (g - b > 35) & (g > 0.49 * r)
    h, w = brass.shape
    points = []
    radius = round(h * 0.08)
    for sx, sy in np.sign(CORNERS):
        u, v = round(w * (0.50 + sx * 0.25)), round(h * (0.50 - sy * 0.24))
        y, x = np.nonzero(brass[v - radius : v + radius, u - radius : u + radius])
        y += v - radius
        x += u - radius
        neighbors = [
            slate[y + dy, x + dx]
            for dy, dx in ((4, 0), (-4, 0), (0, 4), (0, -4), (3, 3), (3, -3), (-3, 3), (-3, -3))
        ]
        mask = np.sum(neighbors, axis=0) >= 4
        if mask.sum() < 4:
            raise ValueError("Missing brass corner in perspective image")
        points.append((x[mask].mean() + 0.5, y[mask].mean() + 0.5))
    return np.array(points)


def projection(rgb):
    """Recover a pinhole projection in tray millimetres from a single frame."""
    pixels = screws(rgb)
    matrix = []
    for (x, y), (u, v) in zip(CORNERS, pixels):
        matrix.extend(([x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]))
    plane = np.r_[np.linalg.solve(matrix, pixels.ravel()), 1].reshape(3, 3)
    h, w = rgb.shape[:2]
    focal = (h / 2) / np.tan(np.deg2rad(32.5) / 2)
    intrinsics = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
    axes = np.linalg.solve(intrinsics, plane)
    axes /= np.linalg.norm(axes[:, :2], axis=0).mean()
    normal = np.cross(axes[:, 0], axes[:, 1])

    def at_height(height):
        # The screws sit 13.7 mm above the floor. The sphere center, rails
        # and red outlines lie on three different planes.
        pose = axes.copy()
        pose[:, 2] += normal * (height - 13.7)
        return intrinsics @ pose

    return at_height


class Tracker:
    def observe(self, rgb, slope):
        """Unproject orange pixels onto the plane of the rolling sphere's center."""
        try:
            plane = projection(rgb)(6)
        except (ValueError, np.linalg.LinAlgError):
            return None
        y, x = np.nonzero(visual.red(rgb))
        pos = np.linalg.inv(plane) @ np.vstack((x + 0.5, y + 0.5, np.ones(len(x))))
        xy = pos[:2] / pos[2]
        valid = np.abs(xy).max(axis=0) < 106
        if valid.sum() < 20:
            return None
        return np.median(xy[:, valid], axis=1) / 1000


class Policy(servo.Policy):
    def reset(self):
        super().reset()
        self.tracker = Tracker()

    def plan(self, image):
        """Test projected cell edges for walls and cell interiors for drop rims."""
        try:
            project = projection(image)
        except (ValueError, np.linalg.LinAlgError):
            return []
        clean, rims = servo.runoff.separate(image)
        r, _, b = np.moveaxis(clean[:, :, :3].astype(np.int16), -1, 0)
        walls = (r < 115) & (b > r + 12)
        # Sample just below rail tops to avoid mistaking the far goal's dark
        # outline for a wall in this oblique view.
        rail, floor = project(12), project(0)

        def sample(mask, plane, cell, radius):
            p = plane @ np.r_[1000 * visual.location(cell), 1]
            x, y = np.rint(p[:2] / p[2]).astype(int)
            return mask[y - radius : y + radius, x - radius : x + radius].mean()

        graph = {
            cell: []
            for cell in product(range(6), repeat=2)
            if sample(rims, floor, cell, 12) <= 0.03
        }
        if (0, 0) not in graph:
            return []
        for (x, y), edges in graph.items():
            for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                midpoint = ((x + a) / 2, (y + b) / 2)
                if (a, b) in graph and sample(walls, rail, midpoint, 3) < 0.16:
                    edges.append((a, b))
        return visual.search(graph, set(), (0, 0))
