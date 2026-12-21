"""Use the two opposing pocket faces to set a calibrated wrist rotation."""

from math import pi
from pathlib import Path
from runpy import run_path

import numpy as np

if __package__:
    from examples.pendulum_dock import stroke
else:
    stroke = run_path(str(Path(__file__).with_name("pendulum_dock.py")))["stroke"]


def bearing(rgb):
    """Intersect camera rays with the pocket plane, 100 mm above the bench."""
    if np.shape(rgb) != (512, 512, 3):
        raise ValueError("Expected the 512 px oblique Bayonet camera")
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    row, col = np.nonzero(np.minimum(g - r, b - r) > 36)
    scale = np.tan(np.deg2rad(12)) / 256
    u, v = (col + 0.5 - 256) * scale, (256 - row - 0.5) * scale
    distance = 420 / (0.80857 - 0.58840 * v)
    pos = distance * u + 1j * (distance * (0.58840 + 0.80857 * v) - 310)
    rim = pos[(abs(pos) > 29) & (abs(pos) < 43)]
    if min(np.sum(rim.real > 0), np.sum(rim.real < 0)) < 45:
        raise ValueError("Could not locate both teal pockets")
    # Squaring folds the opposing arcs onto the same direction.
    return float(np.angle(np.mean(rim**2), deg=True) / 2)


def move(depth, angle, gap, ms):
    low, high = stroke(0, 100), stroke(0, 100, 60, True)
    q = [a - depth * (b - a) / 60 for a, b in zip(low[:7], high[:7])]
    q[-1] -= angle * pi / 180
    return [*q, gap, ms]


def sequence(angle, depth=14):
    return [
        stroke(0, 560, 60, True),
        stroke(0, 430, 60),
        stroke(0, 260, 24),
        move(depth, 0, 24, 360),
        move(depth, angle, 24, 780),
        move(5, angle, 24, 380),
        move(5, angle, 56, 310),
        move(-50, angle, 56, 460),
    ]


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.commands = None

    def act(self, obs):
        if self.commands is None:
            self.commands = sequence(round(bearing(obs["rgb"])))
        return self.commands.pop(0) if self.commands else "stop"
