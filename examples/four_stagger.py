r"""Public RGB baseline for the staggered Four Marbles tray.

    reasoning-bench run --task four-marbles --maze stagger --robot so101 \
        --track servo --camera-only --union-deck --ball paired --seeds 0 \
        --policy examples/four_stagger.py:Policy

Only the search for the pockets changes from four_rail.py. The reset frame
shows all four teal inserts. Their centers can be well inside the tray.
All subsequent commands use the same visual tracking and tilt feedback
as on the original corner tray. No layout or inertia label is supplied.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import four_rail as rail
else:
    rail = SimpleNamespace(**run_path(str(Path(__file__).with_name("four_rail.py"))))


def seats(rgb):
    """Measure one teal recess per quadrant, ignoring the handles outside the deck."""
    center, transform = rail.three_corners(rgb)
    r, g, b = rgb[110:530, 110:530, :3].astype(np.int16).transpose(2, 0, 1)
    y, x = np.nonzero((g - r > 37) & (b - r > 30) & (g > 65))
    points = (np.column_stack((x, y)) + 110.5 - center) @ transform.T
    result = []
    for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
        patch = points[(points[:, 0] * sx > 0.014) & (points[:, 1] * sy > 0.014)]
        if len(patch) < 80:
            raise ValueError("Missing staggered pocket in the Four Marbles reset image")
        result.append(patch.mean(0))
    return np.array(result)


class Policy(rail.Policy):
    """Recalibrate on reset, then keep the original closed-loop joint controller."""

    def act(self, obs):
        if self.step:
            return super().act(obs)
        rgb = obs.get("rgb")
        previous = obs.get("robot", {}).get("target_rad")
        if np.shape(rgb) != (640, 640, 3) or np.shape(previous) != (10,):
            raise ValueError("Use Four Marbles with --robot so101 --track servo --camera-only")
        self.goal = seats(rgb)
        self.step = 1
        q = rail.base.servo.pickup(0)
        return [1.0, 1.0, *np.clip(q - np.asarray(previous), -0.05, 0.05).tolist()]


class Unwedge(Policy):
    """Separate two slow balls sharing a recess before resuming normal steering.

    This variant detects a near-contact pair in four consecutive images.
    The tilt follows the line between their centers for six commands. The
    original angle rate limit applies throughout the pulse and recovery.
    """

    def reset(self):
        super().reset()
        self.blocked = None
        self.stuck = 0
        self.heading = np.zeros(2)
        self.pulse = 0
        self.cooldown = 0
        self.pulses = []

    def jam(self):
        """Return the crowded seat and an outward direction in the tray plane."""
        distances = np.linalg.norm(self.goal[:, None] - self.position, axis=2)
        for k, radii in enumerate(distances):
            i, j = np.argsort(radii)[:2]
            if radii[j] > 0.013 or np.linalg.norm(self.velocity[[i, j]], axis=1).max() > 0.018:
                continue
            direction = self.position[j] - self.position[i]
            length = np.linalg.norm(direction)
            if not 0.010 <= length <= 0.0135:
                continue
            # Push the outer ball away from its neighbor. For a symmetric
            # pair favor a release toward the open middle of the tray.
            if radii[j] - radii[i] < 0.0025 and direction @ self.goal[k] > 0:
                direction = -direction
            return k, direction / length
        return None, None

    def steer(self, rgb, proprio):
        previous = self.tilt.copy()
        regular = super().steer(rgb, proprio)
        if regular is None:
            return None
        if self.cooldown:
            self.cooldown -= 1
            return regular
        if not self.pulse:
            seat, heading = self.jam()
            self.stuck = self.stuck + 1 if seat == self.blocked and seat is not None else 0
            self.blocked = seat
            if self.stuck < 3:
                return regular
            self.stuck = 0
            self.pulses.append((self.step, seat, heading.tolist()))
            self.heading = heading
            self.pulse = 6

        self.pulse -= 1
        if not self.pulse:
            self.cooldown = 9
        self.tilt = previous + rail.base.limit(0.052 * self.heading - previous, 0.0105)
        servo = rail.base.servo
        return servo.CARRY + servo.PITCH * self.tilt[0] - servo.ROLL * self.tilt[1]
