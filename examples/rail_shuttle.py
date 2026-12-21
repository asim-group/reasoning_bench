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

    def timing(self, obs, gap):
        if gap == 8:
            return 110, 1300, self.sign * 2.25
        if self.sign == 1:
            return 590, 840, 2.25
        return 540, 850, -2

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
            wait, move, release = self.timing(obs, gap)
            end = (self.target + gap) * self.sign
            self.commands.extend([stroke(self.probe, wait), stroke(end, move), lift(end + release)])
        if self.i == len(self.commands):
            return "stop"
        self.i += 1
        return self.commands[self.i - 1].copy()


def band_offset(rgb):
    """Red band position relative to the pivot after the return probe, in mm."""
    r, g, b = _image(rgb)[315:351, 125:310].transpose(2, 0, 1)
    _, x = np.nonzero((r - g > 60) & (r - b > 55) & (r > 1.55 * g))
    if len(x) < 70:
        raise ValueError("Missing pendulum tip")
    return _distance(x.mean() + 125.5, 26) - carriage(rgb)


class Swing(Policy):
    """Read the pendulum on the same exposure used to measure clearance.

    Calibrated on the two drive directions at the −35 mm index and +85 mm goal.
    The timing table approximates two different oscillation periods.
    """

    def timing(self, obs, gap):
        if band_offset(obs["rgb_side"]) <= (12 if gap == 2 else 6.5):
            return super().timing(obs, gap)
        wait, move = (400, 900) if gap == 2 else (380, 1000) if self.sign > 0 else (370, 990)
        return wait, move, 2.25 if self.sign > 0 else -2


class OpenFirst(Policy):
    """Keep the seven joint targets fixed while opening the fingers before lifting."""

    def act(self, obs):
        if self.i == 7:
            self.commands.insert(7, [*self.commands[6][:7], 48, 110])
        return super().act(obs)


class TakeUp:
    """Fixed positive drive, −35 mm index and +85 mm target. Uses finger impulses only."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.commands = [
            stroke(0, 560, 60, True),
            stroke(0, 430, 60),
            stroke(0, 260, 28.5),
            stroke(-4, 150),
            stroke(-39, 990),
            stroke(-33, 130),
            stroke(-32, 110),
        ]
        self.i = 0

    def act(self, obs):
        if self.i == 7:
            left, right = obs["pad_history"][-1]["normal_impulse_ns"]
            if left - right > 0.015:
                self.commands.extend([stroke(87, 1480), lift(89.25)])
            else:
                self.commands.extend([stroke(-27, 210), stroke(93, 1500), lift(95.25)])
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


class Hurdle:
    """Calibrated impulse controller for the two 41 mm hurdle development cases."""

    def __init__(self):
        self.reset()

    def reset(self):
        # The approach through the amber station comes from the first five
        # movements of the archived Shuttle 65 Astra trajectory.
        self.path = [
            [-0.25169, -0.325, 0, -2.826, 0, 2.501, 0.53371, 60, 650],
            [-0.25169, -0.142, 0, -2.849, 0, 2.707, 0.53371, 60, 450],
            [-0.25169, -0.142, 0, -2.849, 0, 2.707, 0.53371, 26, 150],
            [-0.35312, -0.174, 0, -2.886, 0, 2.712, 0.43228, 26, 600],
            [-0.35312, -0.1095, 0, -2.8107, 0, 2.7012, 0.43228, 26, 250],
            stroke(-32, 120, 26),
        ]
        self.i = 0

    def act(self, obs):
        if self.i == 6:
            left, right = obs["pad_history"][-1]["normal_impulse_ns"]
            if left - right > 0.015:
                end = 85.9
                self.path.extend(
                    [
                        stroke(10.8093, 200, 26),
                        stroke(66.9555, 190, 26),
                        stroke(end, 280, 26),
                    ]
                )
            else:
                end = 91.9
                self.path.extend(
                    [
                        stroke(12.5777, 200, 26),
                        stroke(68.0608, 200, 26),
                        stroke(87.5, 300, 26),
                        stroke(87.5, 100, 26),
                        stroke(end, 170, 26),
                    ]
                )
            self.path.extend([stroke(end, 510, 48), lift(end)])
        if self.i == len(self.path):
            return "stop"
        self.i += 1
        return self.path[self.i - 1].copy()
