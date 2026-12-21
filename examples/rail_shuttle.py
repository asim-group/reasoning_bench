"""Read the index and drive arrow, visit the index and measure the return stroke.

Calibrated on shuttle seeds 64–67 with fixed 512 px cameras. The controller
takes its only two visual decisions at reset and after reversing the drive.
"""

import re
from pathlib import Path
from runpy import run_path

import numpy as np

if __package__:
    from examples.pendulum_dock import stroke
else:
    stroke = run_path(str(Path(__file__).with_name("pendulum_dock.py")))["stroke"]


def _image(rgb):
    if np.shape(rgb) != (512, 512, 3):
        raise ValueError("Expected the 512 px shuttle side camera")
    return rgb.astype(float)


def _distance(px, plane):
    return float((px - 256) * 2 * (750 + plane) * np.tan(np.deg2rad(31.5 / 2)) / 512)


def legend(rgb):
    """The white arrowhead carries more bright pixels than the straight tail."""
    image = _image(rgb)
    white = image[354:373, 68:109].mean(axis=-1)
    weights = (white - 65).clip(0)
    if weights.sum() < 500:
        raise ValueError("Missing drive arrow")
    direction = 1 if (weights * (np.arange(68, 109) + 0.5 - 88.5)).sum() > 0 else -1
    r, g, b = image[354:372, 179:237].transpose(2, 0, 1)
    amber = (np.minimum(r - g, r - b) - 26).clip(0)
    if amber.sum() < 300:
        raise ValueError("Missing amber index")
    centroid = (amber * (np.arange(179, 237) + 0.5)).sum() / amber.sum()
    return direction, 5 * round(_distance(centroid, 26) / 5)


def carriage(rgb):
    """Estimate the front slide centre from its edges around the pivot cap."""
    r, g, b = _image(rgb)[233:261, 130:318].transpose(2, 0, 1)
    cols = np.flatnonzero((np.minimum(b - r, b - g) > 20).sum(axis=0) >= 5)
    if len(cols) < 12:
        raise ValueError("Missing blue carriage")
    return _distance((cols[0] + cols[-1] + 1) / 2 + 130, 47)


def lift(x):
    low, high = stroke(x, 110, 48), stroke(x, 110, 48, True)
    angles = [0.55 * a + 0.45 * b for a, b in zip(low[:7], high[:7])]
    return [*angles, 48, 110]


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.i = 0
        self.commands = [stroke(0, 560, 60, True), stroke(0, 430, 60), stroke(0, 260, 28.5)]

    def gap(self, obs):
        # The return command aims 10 mm beyond the index. The two
        # calibrations finish about 8 mm and 2 mm past the index.
        return 2 if carriage(obs["rgb_side"]) > self.index_mm + 5 else 8

    def act(self, obs):
        if self.i == 0:
            self.sign, self.index_mm = legend(obs["rgb_side"])
            target = re.search(r"to X=(-?\d+) mm", obs["prompt"])
            if not target:
                raise ValueError("Missing shuttle target")
            self.target = int(target[1])
            self.probe = (self.index_mm + 10) * self.sign
            self.commands.extend(
                [stroke((self.index_mm - 6) * self.sign, 980), stroke(self.probe, 450)]
            )
        if self.i == 5:
            gap = self.gap(obs)
            forward = self.sign == 1
            if gap == 8:
                wait, move, release = 110, 1300, 2.25 if forward else -2.25
            elif forward:
                wait, move, release = 590, 840, 2.25
            else:
                wait, move, release = 540, 850, -2
            end = (self.target + gap) * self.sign
            self.commands.extend([stroke(self.probe, wait), stroke(end, move), lift(end + release)])
        if self.i == len(self.commands):
            return "stop"
        self.i += 1
        return self.commands[self.i - 1].copy()


class Inverted(Policy):
    """Choose the other clearance given the same observed reversal."""

    def gap(self, obs):
        return 10 - super().gap(obs)


class BlindSweep:
    """Fixed sweep successful on a prototype with the stop 5 mm beyond goal."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.commands = iter(
            [
                stroke(0, 560, 60, True),
                stroke(0, 430, 60),
                stroke(0, 260, 28.5),
                stroke(-40, 850),
                stroke(91, 1730),
                stroke(80, 210),
                lift(80),
            ]
        )

    def act(self, obs):
        return next(self.commands, "stop")
