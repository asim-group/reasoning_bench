r"""RGB-guided direct joint control of two SO-101 arms on Four Marbles.

    reasoning-bench run --task four-marbles --robot so101 --track servo \
        --camera-only --seeds 0 --policy examples/four_servo.py:Policy

Calibrated for the standard 640 × 640 overhead view, known tray dimensions,
20 Hz control and the SO-101 home pose. The policy reads only the current
image, measured tilt and previous joint targets. Each action requests two
closed grips and ten joint increments in radians. All four balls share the
same tilt, so the closest free ball and pocket can change during a move.
"""

from itertools import permutations
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import servo_marble as servo
else:
    servo = SimpleNamespace(**run_path(str(Path(__file__).with_name("servo_marble.py"))))


ASSIGNMENTS = np.array(list(permutations(range(4))))
RING = ((-9, 0), (9, 0), (0, -9), (0, 9), (6, 6), (-6, 6), (-6, -6), (6, -6))


def calibration(rgb):
    """Use the four brass fasteners to map pixels to tray-local metres."""
    center, frame = servo.runoff.visual.screws(rgb)
    return center, 0.1135 * np.linalg.inv(frame)


def sockets(rgb, projection=calibration):
    """Measure the four teal seats once, before the tray is lifted."""
    center, transform = projection(rgb)
    r, g, b = rgb[110:530, 110:530, :3].astype(np.int16).transpose(2, 0, 1)
    y, x = np.nonzero((g - r > 45) & (b - r > 35) & (g > 75))
    points = (np.column_stack((x, y)) + 110.5 - center) @ transform.T
    result = []
    for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
        patch = points[(points[:, 0] * sx > 0.07) & (points[:, 1] * sy > 0.07)]
        if len(patch) < 80:
            raise ValueError("Missing pocket in the Four Marbles reset image")
        result.append(patch.mean(0))
    return np.array(result)


def marbles(rgb, slope, projection=calibration):
    """Fit four orange disks even when their silhouettes touch."""
    center, transform = projection(rgb)
    r, g, b = rgb[94:546, 94:546, :3].astype(np.int16).transpose(2, 0, 1)
    mask = (r - g > 60) & (r - b > 82)
    y, x = np.nonzero(mask)
    if len(x) < 700:
        return None
    samples = np.column_stack((x, y))
    # A complete ring of orange pixels is most likely near the center
    # of a ball. A specular highlight can interrupt part of that ring.
    votes = np.zeros(len(y))
    padded = np.pad(mask, 9)
    for dy, dx in RING:
        votes += padded[y + 9 + dy, x + 9 + dx]
    candidates = []
    for _ in range(4):
        k = votes.argmax()
        if votes[k] < 5:
            return None
        candidates.append(samples[k])
        votes[((samples - samples[k]) ** 2).sum(1) < 16**2] = 0

    centers = np.array(candidates)
    for _ in range(3):
        cluster = ((samples[:, None] - centers) ** 2).sum(2).argmin(1)
        if np.min(np.bincount(cluster, minlength=4)) < 150:
            return None
        centers = np.array([samples[cluster == i].mean(0) for i in range(4)])
    # The ball centers are 7.5 mm below the plane of the fasteners.
    return (centers + 94.5 - center) @ transform.T + 0.0075 * slope


def limit(vector, bound):
    return vector * min(1.0, bound / max(np.linalg.norm(vector), 1e-8))


class Policy:
    projection = staticmethod(calibration)

    def __init__(self):
        self.reset()

    def reset(self):
        self.step = 0
        self.tilt = np.zeros(2)
        self.position = None
        self.velocity = np.zeros((4, 2))
        self.aim = None
        self.count = 0

    def steer(self, rgb, proprio):
        roll, pitch = proprio[3:5]
        slope = np.array([pitch, -roll])
        new = marbles(rgb, slope, self.projection)
        if new is None:
            return None
        if self.position is not None:
            # Associate identical balls by the least total prediction error.
            estimate = self.position + 0.05 * self.velocity
            cost = ((new[ASSIGNMENTS] - estimate) ** 2).sum((1, 2))
            new = new[ASSIGNMENTS[cost.argmin()]]
            # Correct the interval mean velocity by half a frame of rolling
            # acceleration, using (5/7) g ≈ 7 m/s² per radian of tilt.
            self.velocity = (new - self.position) / 0.05 + 0.175 * slope
        self.position = new
        errors = self.goal - new[:, None]
        dist = np.linalg.norm(errors, axis=2)
        # A ball near the bottom can still oscillate. Steer the next one
        # gently and reconsider any ball that rolls back out.
        occupied = dist.min(0) < 0.0056
        self.count = int(occupied.sum())
        if self.count == 4:
            target = np.zeros(2)
            self.aim = None
        else:
            seated = np.argmin(dist[:, occupied], axis=0)
            dist[seated, :] = np.inf
            dist[:, occupied] = np.inf
            i, j = np.unravel_index(dist.argmin(), (4, 4))
            self.aim = (int(i), int(j))
            wanted = limit(1.8 * errors[i, j], 0.107)
            target = limit((wanted - self.velocity[i]) * 6.0 / 7, 0.031)
        self.tilt += limit(target - self.tilt, 0.0105)
        return servo.CARRY + servo.PITCH * self.tilt[0] - servo.ROLL * self.tilt[1]

    def act(self, obs):
        rgb = obs.get("rgb")
        previous = obs.get("robot", {}).get("target_rad")
        if np.shape(rgb) != (640, 640, 3) or np.shape(previous) != (10,):
            raise ValueError("Use Four Marbles with --robot so101 --track servo --camera-only")
        if self.step == 0:
            self.goal = sockets(rgb, self.projection)
        q = servo.pickup(self.step) if self.step < 29 else self.steer(rgb, obs["proprio"])
        if q is None:
            return "stop"
        self.step += 1
        return [1.0, 1.0, *np.clip(q - np.asarray(previous), -0.05, 0.05).tolist()]
