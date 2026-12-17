"""Feedback for a shared tray, using the public ball and pocket measurements."""

import numpy as np
from marble_maze.control import LIFT, handles

APPROACH_SPEED = 0.13  # m/s
SETTLING_RADIUS = 0.0055  # m, a steering threshold independent of the scoring tolerance
TILT_LIMIT = 0.045  # radians
TILT_STEP = 0.012  # radians per 50 ms


def _limit(vector, magnitude):
    return vector * (magnitude / max(magnitude, np.linalg.norm(vector)))


class FourMarblesPolicy:
    """Seat one marble at a time and steer gently enough to keep the others seated."""

    def __init__(self):
        self.tilt = np.zeros(2)

    def act(self, obs):
        if not obs["grasped"]:
            self.tilt.fill(0)
            return handles(0)
        if obs["proprio"][2] < 0.06:
            return handles(LIFT)

        balls = np.asarray(obs["marbles"])
        errors = np.asarray(obs["pockets"])[None, :, :] - balls[:, None, :2]
        distances = np.linalg.norm(errors, axis=2)
        # A ball crossing the centre may still be settling. Tilt gently toward
        # the next target while it rolls to a stop, then recheck its position.
        occupied = np.logical_or(obs["occupied"], distances.min(axis=0) < SETTLING_RADIUS)
        if occupied.all():
            return handles(LIFT)
        seated = np.argmin(distances[:, occupied], axis=0)
        distances[seated, :] = np.inf
        distances[:, occupied] = np.inf
        ball, pocket = np.unravel_index(distances.argmin(), distances.shape)

        # Slow the nearest free ball before it reaches the rim. Correct velocity
        # over 1/8 s. For a solid rolling sphere, (5/7) g is about 7 m/s² per radian.
        velocity = _limit(1.9 * errors[ball, pocket], APPROACH_SPEED)
        target = _limit((8 / 7) * (velocity - balls[ball, 2:]), TILT_LIMIT)
        self.tilt += _limit(target - self.tilt, TILT_STEP)
        x, y = self.tilt
        return handles(LIFT, -y, x)
