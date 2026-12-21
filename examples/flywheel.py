"""Estimate the signed marker angle, identify rotor load and set a single wrist release."""

from pathlib import Path
from runpy import run_path

import numpy as np

if __package__:
    from examples.bayonet import move, sequence
else:
    bayonet = run_path(str(Path(__file__).with_name("bayonet.py")))
    move, sequence = bayonet["move"], bayonet["sequence"]


def marker(rgb):
    """Project teal pixels onto the 92.3 mm scale. The ivory pointer starts at -45°."""
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    row, col = np.nonzero((np.minimum(g - r, b - r) > 36) & (2 * g - r - b > 36))
    scale = np.tan(np.deg2rad(15.5)) / 256
    u, v = (col + 0.5 - 256) * scale, (256 - row - 0.5) * scale
    d = 427.7 / (0.80857 - 0.58840 * v)
    position = d * u + 1j * (d * (0.58840 + 0.80857 * v) - 310)
    rim = position[(abs(position) >= 92) & (abs(position) <= 108)]
    if rim.size < 12:
        raise ValueError("The teal scale index is obscured")
    return (np.angle(rim.mean(), deg=True) + 225) % 360 - 180


def coast(target, heavy, paired=False):
    sign = 1 if target > 0 else -1
    lead = target - sign * 70
    if paired:
        end = lead + sign * 55
        return [
            move(0, lead, 22, 700),
            move(0, end, 48, 2880 if heavy else 820),
            move(-60, end, 64, 600),
        ]
    end = lead + sign * 75
    return [
        move(0, lead, 24, 700),
        move(0, end, 48, 2600 if heavy else 1300),
        move(-60, end, 64, 600),
    ]


class Policy:
    probe_deg = 9
    threshold_n = 0.9

    def __init__(self):
        self.reset()

    def reset(self):
        self.commands = None
        self.probed = False

    def heavy(self, obs):
        return sum(obs["pad_history"][-1]["downward_n"]) > self.threshold_n

    def act(self, obs):
        if self.commands is None:
            self.target = round(marker(obs["rgb"]) / 15) * 15
            self.commands = [*sequence(0)[:3], move(0, self.probe_deg, 24, 100)]
        if not self.commands and not self.probed:
            self.probed = True
            self.commands = coast(self.target, self.heavy(obs), "0.0028" in obs["prompt"])
        return self.commands.pop(0) if self.commands else "stop"


class Fixed(Policy):
    """Same visual targeting and probe, always use the light-rotor timing."""

    def heavy(self, obs):
        return False


class Gentle(Policy):
    """Reduce the probe angle so the last joint stays below its rated speed."""

    probe_deg = 7
    threshold_n = 0.6


class Lift:
    """A fixed rising flick found during development on the +90 degree pair."""

    def reset(self):
        self.commands = [
            *sequence(0)[:3],
            move(0, 44, 24, 700),
            move(0, 44, 27.4, 300),
            move(-40, 50, 48.5, 100),
            move(-60, 50, 64, 600),
        ]

    def __init__(self):
        self.reset()

    def act(self, obs):
        return self.commands.pop(0) if self.commands else "stop"


class Slip(Lift):
    """A two-stage wrist impulse calibrated on seeds 12 and 13."""

    def reset(self):
        self.commands = [
            *sequence(0)[:3],
            move(0, 39, 24, 740),
            move(0, 45, 27.7, 100),
            move(-18, 75, 48, 100),
            move(-60, 75, 64, 600),
        ]
