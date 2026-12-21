"""Probe the one-way vane with the ball before choosing a side to cross.

Use the SO-101 servo track with an uncovered tray and the perspective camera.
Escapement also supports the inspection and skylight lenses. For example

    reasoning-bench run --task marble-maze --maze escapement --robot so101 --track servo \
        --camera-only --camera skylight --seeds 0 --policy examples/turnstile_marble.py:Policy

The 20 Hz controller sees RGB, measured tilt and the previous motor targets.
The reset image supplies the route. Later images reveal how far the violet
vane turns when the ball nudges its right side. The ball backs away before
the controller chooses a crossing, so it has to retain the probe reading.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import perspective_marble as camera
else:
    camera = SimpleNamespace(**run_path(str(Path(__file__).with_name("perspective_marble.py"))))

servo = camera.servo


def violet(rgb):
    """Separate the vane from slate walls, brass screws and the orange ball."""
    r, g, b = np.moveaxis(rgb[:, :, :3].astype(np.int16), -1, 0)
    return (b > g + 26) & (r > g + 16)


def vane_angle(rgb, east):
    """Apparent angle in the image relative to a closed vane, in radians."""
    y, x = np.nonzero(violet(rgb))
    if len(x) < 20:
        return None
    u, v = x - x.mean(), y.mean() - y
    if east:
        u, v = -v, u
    # The long principal axis has a half-turn ambiguity. Only use this during
    # the small probing motion, well before the blade swings through 90°.
    return np.arctan2(2 * np.mean(u * v), np.mean(u * u - v * v)) / 2


class Policy(camera.Policy):
    def reset(self):
        super().reset()
        self.age = 0
        self.signal = []
        self.side = None
        self.cleared = False

    def plan(self, image):
        # The turnstile is traversable. Exclude its color during wall detection.
        clean = image.copy()
        clean[violet(image)] = 205
        return super().plan(clean)

    def choose_side(self):
        """Choose the right lane on a visible swing, left on a blocked tap."""
        return 1 if max(self.signal) > 0.21 else -1

    def act(self, obs):
        if self.step == 0 and obs.get("start_at_gate"):
            # Reconstruct the approach from the last three camera exposures.
            # No controller state from the scripted lift survives the handoff.
            self.path = self.plan(obs["rgb"])
            if not self.path:
                return "stop"
            self.index = len(self.path) - 1
            self.step = obs["step"]
            self.tilt = np.array([obs["proprio"][4], -obs["proprio"][3]])
            for frame in obs["rgb_history"]:
                position = self.tracker.observe(servo.runoff.separate(frame)[0], self.tilt)
                if position is None:
                    return "stop"
                self.positions.append(position)
        return super().act(obs)

    def waypoint(self, image, position):
        # Coordinates in mm relative to the goal, along the local right and
        # forward axes. Stop short of the hinge, withdraw, then line up again.
        east = self.path[-2] == (4, 5)
        if self.age < 14:
            right, forward = 5, -36
        elif self.age < 37:
            angle = vane_angle(image, east)
            if angle is not None:
                self.signal.append(angle)
            right, forward = 5, -21.5
        elif self.age < 65:
            right, forward = 0, -36
        elif self.age < 84:
            if self.side is None:
                if not self.signal:
                    return None
                self.side = self.choose_side()
            right, forward = 9.4 * self.side, -36
        elif self.cleared or position[0 if east else 1] > 0.083:
            self.cleared = True
            right, forward = 0, 0
        else:
            right, forward = 9.4 * self.side, -2
        self.age += 1
        offset = (forward, -right) if east else (right, forward)
        return (90 + np.array(offset)) * 0.001

    def steer(self, image, proprio):
        if self.index < len(self.path) - 1:
            return super().steer(image, proprio)
        slope = np.array([proprio[4], -proprio[3]])
        position = self.tracker.observe(servo.runoff.separate(image)[0], slope)
        if position is None:
            return None
        self.positions.append(position)
        target = self.waypoint(image, position)
        if target is None:
            return None
        # Three consecutive images span 100 ms. Estimate current velocity
        # from their displacement and the measured acceleration due to tilt.
        velocity = (self.positions[-1] - self.positions[0]) / 0.1 + 0.35 * slope
        requested = np.clip((11 * (target - position) - 5 * velocity) / 7, -0.025, 0.025)
        self.tilt += np.clip(requested - self.tilt, -0.010, 0.010)
        return servo.CARRY + servo.PITCH * self.tilt[0] - servo.ROLL * self.tilt[1]


class EarlyRetreat(Policy):
    """Back away after two clear RGB readings instead of completing the push."""

    def reset(self):
        super().reset()
        self.open_frames = 0

    def waypoint(self, image, position):
        if 14 <= self.age < 37:
            angle = vane_angle(image, self.path[-2] == (4, 5))
            self.open_frames = self.open_frames + 1 if angle is not None and angle > 0.21 else 0
            if self.open_frames >= 2:
                # The first confirmed angle already entered the inherited
                # signal buffer. Retain the normal retreat and lane choice.
                self.age = 37
        return super().waypoint(image, position)


class TimedPolicy(Policy):
    """Retry on a fixed clock, with RGB marble tracking and no gate-angle sensing.

    Try the right lane first. A successful dwell ends the episode automatically.
    Otherwise back away and make a second attempt on the left. The schedule
    does not depend on the ball's progress once the last cell is reached.
    """

    def waypoint(self, image, position):
        if self.age < 19:
            right, forward = 9.4, -36
        elif self.age < 51:
            right, forward = 9.4, -2
        elif self.age < 94:
            right, forward = 0, 0
        elif self.age < 126:
            right, forward = 0, -36
        elif self.age < 145:
            right, forward = -9.4, -36
        elif self.age < 177:
            right, forward = -9.4, -2
        else:
            right, forward = 0, 0
        self.age += 1
        east = self.path[-2] == (4, 5)
        offset = (forward, -right) if east else (right, forward)
        return (90 + np.array(offset)) * 0.001
