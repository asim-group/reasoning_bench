r"""Direct seven-joint Pendulum Dock baseline calibrated on the 85 mm target pair.

    reasoning-bench run --task pendulum-dock --level 3 --interface servo \
        --camera-only --seeds 0 1 --max-calls 8 \
        --policy examples/pendulum_dock.py:Policy

The actor measures the red tip after the same 12 mm carriage probe on every
trial. Two calibrated motion profiles cancel different swing periods. On new
targets the terminal positions shift with the instruction, while the probe,
timings and correction distances stay fixed. This is a two-regime baseline.
"""

import re

import numpy as np

# Offline motor calibration for this Panda fixture. Each column gives one
# absolute joint target in radians, in ascending powers of X / 100 mm.
# Both curves use Y = 150 mm. DOWN and UP have Z = 143 and 203 mm.
DOWN = [
    [-0.2228574, -0.1403831, -0.0313175, -2.8492787, -0.0104458, 2.7089436, 0.541013],
    [0.1246934, -0.0659562, 0.1540697, -0.0771792, 0.0462857, 0.0107696, 0.2355568],
    [0.0167365, 0.0312815, 0.0105584, 0.040685, 0.0311638, -0.0084281, -0.0028217],
    [-0.0032702, 0.0035447, -0.0044861, 0.0025609, -0.0114192, 0.0015328, 0.0028947],
    [-0.0033727, -0.0002508, 0.0007801, -0.0003795, -0.0031037, -0.0001538, 0.0007643],
    [0.0004812, -0.0002759, -5.49e-05, -0.0001852, 0.0007186, -4.81e-05, -0.0003284],
]
UP = [
    [-0.2250167, -0.3325812, -0.0294796, -2.8221976, -0.0158651, 2.4896893, 0.5451281],
    [0.1345996, -0.0806965, 0.1462514, -0.0752012, 0.0750872, -0.006229, 0.2138687],
    [0.0212603, 0.036643, 0.0034185, 0.0401274, 0.0215485, -0.0016908, 0.0034876],
    [-0.0060076, 0.0052198, -0.0013211, 0.0023202, -0.0092172, 0.0030562, 0.0013946],
    [-0.0029793, -0.0004415, 0.0010617, -0.0004144, -0.0006148, -0.0002078, -0.0008955],
    [0.0005788, -0.0004355, -0.0002512, -0.0001326, 0.0002115, -0.0002114, 3.47e-05],
]


def stroke(x_mm, duration_ms, gap_mm=24, raised=False):
    """Emit the seven motor targets, jaw aperture and movement time."""
    angles = np.polynomial.polynomial.polyval(x_mm / 100, UP if raised else DOWN)
    return [*angles.tolist(), gap_mm, duration_ms]


def tip_x_mm(rgb):
    """Locate the red band using the fixed 31.5 degree side lens."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[0] != rgb.shape[1] or rgb.shape[2] != 3:
        raise ValueError("Pendulum Dock requires a square RGB side image")
    width = rgb.shape[0]
    r, g, b = rgb[int(0.58 * width) : int(0.68 * width)].astype(np.int16).transpose(2, 0, 1)
    _, x = np.nonzero((r - g > 60) & (r - b > 55) & (r > 1.55 * g))
    if len(x) < 0.00025 * width**2:
        raise ValueError("Red pendulum band missing after the probe")
    return (float(x.mean()) + 0.5 - width / 2) * (2 * 856 * np.tan(np.deg2rad(31.5) / 2) / width)


class Policy:
    """Use one visual swing measurement and the measured horizontal wrist position."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.path = [stroke(-100, 560, 60), stroke(-100, 260), stroke(-88, 180)]
        self.index = 0
        self.goal = None
        self.lead_mm = None
        self.short = None

    def short_period(self, obs):
        self.lead_mm = tip_x_mm(obs.get("rgb_side")) - obs["tip_mm"][0]
        return bool(self.lead_mm > 7.5)

    def act(self, obs):
        if self.index == 0:
            goal = re.search(r"from -100 to ([0-9.]+) mm", obs["prompt"])
            if not goal:
                raise ValueError("Expected a Pendulum Dock target in millimetres")
            self.goal = float(goal[1])
        if self.index == 3:
            self.short = self.short_period(obs)
            # Finish with a short corrective stroke. The longer-period load
            # needs a reversal. The shorter-period load keeps moving right.
            offset, travel, brake = (5.503, 690, 160) if self.short else (-34.6832, 810, 130)
            self.path.extend(
                [
                    stroke(self.goal - offset, travel),
                    stroke(self.goal, brake),
                    stroke(self.goal, 240, 54, True),
                ]
            )
        if self.index == len(self.path):
            return "stop"
        self.index += 1
        return self.path[self.index - 1].copy()


class Inverted(Policy):
    """Negative control using the opposite correction after the identical probe."""

    def short_period(self, obs):
        return not super().short_period(obs)


class AlwaysShort(Policy):
    """Use the shorter-period calibration without reading the probe."""

    def short_period(self, obs):
        return True


class AlwaysLong(Policy):
    """Use the longer-period calibration without reading the probe."""

    def short_period(self, obs):
        return False
