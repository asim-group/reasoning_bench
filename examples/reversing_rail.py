"""Fixed probe and two calibrated braking trajectories for Reversing Rail.

Read only the instruction and a 512 px side image after the fourth command.
The initial calibration is specific to the Panda mount and the first pair.
"""

import re
from pathlib import Path
from runpy import run_path

import numpy as np

if __package__:
    from examples.pendulum_dock import stroke
else:
    stroke = run_path(str(Path(__file__).with_name("pendulum_dock.py")))["stroke"]


def read_drive(rgb):
    """Infer signed gain from the width and centre of the blue carriage."""
    if np.shape(rgb) != (512, 512, 3):
        raise ValueError("Expected the 512 px side camera")
    r, g, b = rgb[233:261, 180:332].astype(float).transpose(2, 0, 1)
    # Require a vertical run of blue to exclude isolated pixels and glints.
    columns = np.flatnonzero((np.minimum(b - r, b - g) > 20).sum(axis=0) >= 5)
    if len(columns) < 12:
        raise ValueError("Cannot locate the blue carriage")
    center = (columns[0] + columns[-1] + 1) / 2 + 180
    scale = 2 * 797 * np.tan(np.deg2rad(31.5 / 2)) / 512
    estimated = (center - 256) * scale / 12
    if not 0.6 < abs(estimated) < 1.5:
        raise ValueError("Probe did not produce the expected movement")
    return min((-1.25, -1.0, -0.8, 0.8, 1.0, 1.25), key=lambda r: abs(r - estimated))


class Policy:
    """Adjust the endpoint for gearing and reuse the original braking times."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.commands = [
            stroke(0, 560, 60, True),
            stroke(0, 430, 60),
            stroke(0, 260, 28.5),
            stroke(12, 180),
        ]
        self.index = 0

    def drive(self, obs):
        return read_drive(obs.get("rgb_side"))

    def act(self, obs):
        if self.index == 4:
            target = re.search(r"to X=(-?\d+) mm", obs["prompt"])
            if not target:
                raise ValueError("Missing output target in millimetres")
            x = int(target[1]) / self.drive(obs)
            middle, move, brake = (-94.9512, 730, 230) if x < 0 else (72.7519, 950, 320)
            self.commands.extend(
                [
                    stroke(middle * abs(x) / 85, move),
                    stroke(x, brake),
                    stroke(x, 240, 54, True),
                ]
            )
        if self.index == len(self.commands):
            return "stop"
        self.index += 1
        return self.commands[self.index - 1].copy()


class Inverted(Policy):
    """Use the opposite transmission sign after an identical probe."""

    def drive(self, obs):
        return -super().drive(obs)


class AlwaysForward(Policy):
    """Ignore images and assume a direct 1:1 connection."""

    def drive(self, obs):
        return 1.0


class Gentle(Policy):
    """Measure a 1.5 mm probe, then glide with fixed timing for every load.

    Compare the blue carriage immediately before and after the fourth
    command. This requires subpixel precision at the calibrated side lens.
    The two withdrawal offsets were selected on development seeds 0–7.
    Neither the pendulum angle nor the suspended inertia is estimated.
    """

    def reset(self):
        super().reset()
        self.commands[3] = stroke(1.5, 450)
        self.before = None

    @staticmethod
    def _blue_center(rgb):
        if np.shape(rgb) != (512, 512, 3):
            raise ValueError("Expected the 512 px side camera")
        # Use the top of the carriage, away from the rotating pivot.
        r, g, b = rgb[230:240, 195:318].astype(float).transpose(2, 0, 1)
        weights = (np.minimum(b - r, b - g) - 3).clip(0)
        if weights.sum() == 0:
            raise ValueError("Cannot locate the blue carriage")
        columns = np.arange(195, 318) + 0.5 - 256
        return float((weights * columns).sum() / weights.sum())

    def drive(self, obs):
        after = self._blue_center(obs.get("rgb_side"))
        # This cropped centroid shifts by about one pixel per mm.
        estimate = (after - self.before) / 1.5
        return min((-0.8, -1.0, -1.25, 0.8, 1.0, 1.25), key=lambda r: abs(r - estimate))

    def act(self, obs):
        if self.index == 3:
            self.before = self._blue_center(obs.get("rgb_side"))
        if self.index != 4:
            return super().act(obs)
        target = re.search(r"to X=(-?\d+) mm", obs["prompt"])
        if not target:
            raise ValueError("Missing output target in millimetres")
        x = int(target[1]) / self.drive(obs)
        release = x - (2 if x < 0 else 0.5)
        low = stroke(release, 110, 48)
        high = stroke(release, 110, 48, True)
        angles = [0.55 * a + 0.45 * b for a, b in zip(low[:7], high[:7])]
        self.commands.extend([stroke(x, 1480), [*angles, 48, 110]])
        self.index += 1
        return self.commands[4].copy()


class Slotted(Gentle):
    """Probe through the slot and time the approach for each drive direction.

    Calibrated on the first slotted pair. A longer positive stroke after
    the probe needs an extra stationary command before the glide.
    """

    def reset(self):
        super().reset()
        self.commands[3] = stroke(10, 180)

    def drive(self, obs):
        displacement = self._blue_center(obs.get("rgb_side")) - self.before
        mm = displacement * 2 * 797 * np.tan(np.deg2rad(31.5 / 2)) / 512
        signed = (mm + np.sign(mm) * 4) / 10
        return min((-1.25, -1.0, -0.8, 0.8, 1.0, 1.25), key=lambda r: abs(r - signed))

    def act(self, obs):
        if self.index == 3:
            self.before = self._blue_center(obs.get("rgb_side"))
        if self.index == 4:
            target = re.search(r"to X=(-?\d+) mm", obs["prompt"])
            if not target:
                raise ValueError("Missing output target in millimetres")
            ratio = self.drive(obs)
            x = int(target[1])
            goal = (x + (4 if x > 0 else -4)) / ratio
            if goal > 0:
                self.commands.append(stroke(10, 190))
            self.commands.append(stroke(goal, 1120 if goal < 0 else 840))
            release = goal + (-2 if goal < 0 else 1.5)
            low = stroke(release, 110, 48)
            high = stroke(release, 110, 48, True)
            angles = [0.55 * a + 0.45 * b for a, b in zip(low[:7], high[:7])]
            self.commands.append([*angles, 48, 110])
        if self.index == len(self.commands):
            return "stop"
        self.index += 1
        return self.commands[self.index - 1].copy()
