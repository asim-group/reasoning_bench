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


def dial_marks(rgb, eye):
    """Back-project teal paint and ivory pointer pixels onto their own planes."""
    origin = np.asarray(eye, dtype=float)
    back = origin - (0, 0, 75)
    back /= np.linalg.norm(back)
    right = np.cross((0, 0, 1), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    r, g, b = np.asarray(rgb, dtype=np.int16).transpose(2, 0, 1)

    def annulus(mask, height, lo, hi):
        row, col = np.nonzero(mask)
        uv = np.column_stack((col + 0.5 - 256, 256 - row - 0.5))
        ray = uv @ np.stack((right, up)) * (np.tan(np.deg2rad(15.5)) / 256) - back
        xyz = origin + (height - origin[2]) * ray / ray[:, 2, None]
        xy = xyz[:, 0] + 1j * xyz[:, 1]
        return xy[(abs(xy) >= lo) & (abs(xy) <= hi)]

    teal = (np.minimum(g - r, b - r) > 36) & (2 * g - r - b > 36)
    target = annulus(teal, 92.3, 92, 108)
    ivory = (r > 165) & (g > 155) & (b > 128) & (r >= b) & (r - b < 60)
    line = annulus(ivory, 107.3, 52, 86)
    # Reject the broad white wrist by comparing a narrow angular sector with
    # its two flanks. Keep only the paint close to the winning direction.
    hist = np.histogram(np.angle(line, deg=True), bins=360, range=(-180, 180))[0]
    middle = sum(np.roll(hist, shift) for shift in range(-2, 3))
    narrow = middle - np.maximum(np.roll(middle, -8), np.roll(middle, 8))
    direction = np.deg2rad(narrow.argmax() - 179.5)
    line = line[abs(np.angle(line * np.exp(-1j * direction), deg=True)) < 4]
    return target, line, int(narrow.max())


def relative_turn(rgb, rgb_side):
    """Use the clearer view of each mark, which can differ while grasping."""
    views = [dial_marks(rgb, (-90, -300, 540)), dial_marks(rgb_side, (390, 110, 490))]
    target = max((v[0] for v in views), key=len)
    _, line, strength = max(views, key=lambda v: v[2])
    if len(target) < 30 or strength < 30:
        raise ValueError("Flywheel markers are obscured")
    return float(np.angle(target.mean() / line.mean(), deg=True))


def release(target, heavy, high_drag):
    timing = ((1430, 820), (2880, 1700))
    sign = 1 if target > 0 else -1
    lead = target - sign * 70
    end = lead + sign * 55
    return [
        move(0, lead, 22, 700),
        move(0, end, 48, timing[heavy][high_drag]),
        move(-60, end, 64, 600),
    ]


class Twist(Gentle):
    """Probe acceleration and sustained resistance with separate wrist motions."""

    def direction(self, obs):
        return round(relative_turn(obs["rgb"], obs["rgb_side"]) / 15) * 15

    def probes(self):
        return [move(0, self.probe_deg, 24, 100), move(0, -35, 24, 750)]

    def identify(self, history):
        heavy = sum(history[3]["downward_n"]) > self.threshold_n
        high_drag = abs(history[4]["yaw_impulse_mnms"]) >= 2
        return heavy, high_drag

    def act(self, obs):
        if self.commands is None:
            self.target = self.direction(obs)
            self.commands = [*sequence(0)[:3], *self.probes()]
        if not self.commands and not self.probed:
            self.probed = True
            self.commands = release(self.target, *self.identify(obs["pad_history"]))
        return self.commands.pop(0) if self.commands else "stop"


class Correlated(Twist):
    """Reuse the old inertia-to-drag relationship without reading twist."""

    def identify(self, history):
        heavy = sum(history[3]["downward_n"]) > self.threshold_n
        return heavy, not heavy


class Reverse(Twist):
    """Subtract equal-duration opposite sweeps to reject a constant torque bias."""

    def probes(self):
        return [move(0, 7, 24, 100), move(0, -37, 24, 750), move(0, 7, 24, 750)]

    def identify(self, history):
        heavy = sum(history[3]["downward_n"]) > self.threshold_n
        difference = history[5]["yaw_impulse_mnms"] - history[4]["yaw_impulse_mnms"]
        return heavy, difference >= 4


class Grip(Twist):
    """Estimate drag from the ordinary normal impulse during a loose reversal."""

    def probes(self):
        return [
            move(0, 7, 24, 100),
            move(0, -38, 28.2, 850),
            move(0, 40, 27.9, 1400),
            move(0, 40, 24, 290),
        ]

    def identify(self, history):
        heavy = sum(history[3]["downward_n"]) > self.threshold_n
        impulse = sum(history[5]["normal_impulse_ns"])
        return heavy, impulse > (1.88 if heavy else 1.445)


class IndexOnly(Twist):
    """Read the teal mark and presume the first pointer orientation."""

    def direction(self, obs):
        target = dial_marks(obs["rgb"], (-90, -300, 540))[0]
        if len(target) < 30:
            raise ValueError("Flywheel index is obscured")
        angle = np.angle(target.mean(), deg=True) + 148
        return round(angle / 15) * 15
