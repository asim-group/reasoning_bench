r"""Direct paired SO-101 control on the overhead Four Marbles Deflect tray.

    reasoning-bench run --task four-marbles --maze deflect --robot so101 \
        --track servo --camera-only --union-deck --ball paired --seeds 0 \
        --policy examples/four_deflect.py:Policy

The first overhead image gives the socket centers and dark backplates.
The policy uses the standard shallow-tray controller until motion stalls.
Its detour and release rules assume the nominal bumper dimensions. The
agent never receives object positions, inertia labels or a layout ID.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import four_shallow as shallow
else:
    shallow = SimpleNamespace(**run_path(str(Path(__file__).with_name("four_shallow.py"))))

Naive = shallow.Policy
Track = shallow.interior.Policy
servo = shallow.base.servo
limit = shallow.base.limit


class Detour(Naive):
    """Try local waypoints around an observed guard immediately after pickup."""

    def reset(self):
        super().reset()
        self.route = None
        self.sign = 0
        self.started = 0
        self.shields = []

    def act(self, obs):
        k = self.step
        result = super().act(obs)
        if k == 0:
            center, transform = self.projection(obs["rgb"])
            self.shields = []
            for g in self.goal:
                n = g / np.linalg.norm(g)
                t = np.array([-n[1], n[0]])
                # dark metal across most of the radial approach
                sample = g - 0.023 * n + np.linspace(-0.015, 0.015, 11)[:, None] * t
                uv = np.rint(sample @ np.linalg.inv(transform).T + center - 0.5).astype(int)
                pixels = obs["rgb"][uv[:, 1], uv[:, 0]]
                self.shields.append(bool((pixels.mean(1) < 133).sum() >= 6))

        return result

    def steer(self, rgb, proprio):
        old = self.tilt.copy()
        q = Track.steer(self, rgb, proprio)
        if q is None or self.count == 4:
            return q
        dist = np.linalg.norm(self.goal[None, :] - self.position[:, None], axis=-1)
        filled = dist.min(0) < 0.0056
        dist[np.argmin(dist[:, filled], axis=0), :] = np.inf
        dist[:, filled] = np.inf
        # Commit through the detour, then reconsider the nearest free ball.
        if (
            self.route is None
            or not np.isfinite(dist[self.route])
            or self.step >= self.started + 155
        ):
            i, j = np.unravel_index(dist.argmin(), dist.shape)
            self.route = int(i), int(j)
            self.sign = 0
            self.started = self.step
        i, j = self.route
        self.aim = self.route
        u = self.goal[j]
        p = self.position[i]
        n = u / np.linalg.norm(u)
        t = np.array([-n[1], n[0]])
        x, y = np.array([n, t]) @ (p - u)
        if self.shields[j]:
            # Select a flank with rail clearance. Travel around the lip
            # before approaching the socket from the outside of the tray.
            if self.sign == 0:
                self.sign = 1 if y > 0 else -1
                if abs(y) < 0.025 and np.max(np.abs(u + 0.020 * n + self.sign * 0.032 * t)) > 0.102:
                    self.sign *= -1
            if x < -0.018 and abs(y) < 0.029:
                u = u - 0.035 * n + self.sign * 0.038 * t
            elif x < 0.014 and abs(y) > 0.014:
                u = u + 0.024 * n + self.sign * 0.033 * t
            elif abs(y) > 0.010 and x > 0.008:
                u = u + 0.018 * n
        v = limit(2.4 * (u - p), 0.085)
        target = limit(6 * (v - self.velocity[i]) / 7, 0.021 if self.count else 0.031)
        self.tilt = old + limit(target - old, 0.0105)
        return servo.CARRY + servo.PITCH * self.tilt[0] - servo.ROLL * self.tilt[1]


class Unjam(Detour):
    """Push through the open end if two balls settle inside one guard."""

    def reset(self):
        super().reset()
        self.jam_seat = None
        self.jammed = 0
        self.pause = 0
        self.release = 0
        self.attempt = 0

    def steer(self, rgb, proprio):
        old = self.tilt.copy()
        q = super().steer(rgb, proprio)
        if q is None or self.count == 4:
            return q
        if self.pause:
            self.pause -= 1
            return q
        if not self.release:
            idx, direction = self.jam()
            self.jammed = self.jammed + 1 if idx is not None and idx == self.jam_seat else 0
            self.jam_seat = idx
            if self.jammed < 4:
                return q
            self.jammed = 0
            self.attempt += 1
            self.heading = (
                self.goal[idx] / np.linalg.norm(self.goal[idx]) if self.shields[idx] else direction
            )
            self.pair = np.argsort(np.linalg.norm(self.position - self.goal[idx], axis=1))[:2]
            self.release = min(13, 10 + self.attempt)
            self.pulses.append((self.step, idx, self.heading.tolist()))
        i, j = self.pair
        self.release -= 1
        self.tilt = old + limit(self.heading * (0.070 if self.attempt < 2 else 0.081) - old, 0.0105)
        if np.linalg.norm(self.position[i] - self.position[j]) > 0.022 or not self.release:
            self.release = 0
            self.pause = 20
            self.route = None
        return servo.CARRY + servo.PITCH * self.tilt[0] - servo.ROLL * self.tilt[1]


class Policy(Unjam):
    """Switch to detours only after 16 consecutive slow target observations."""

    def reset(self):
        super().reset()
        self.idle = 0
        self.recovery_step = None

    def steer(self, rgb, proprio):
        if self.recovery_step is not None:
            return super().steer(rgb, proprio)
        q = Naive.steer(self, rgb, proprio)
        if self.aim is not None and np.linalg.norm(self.velocity[self.aim[0]]) < 0.006:
            self.idle += 1
        else:
            self.idle = 0
        if self.idle >= 16:
            self.recovery_step = self.step
            self.jam_seat = None
            self.jammed = 0

        return q
