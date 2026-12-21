r"""Control a wide-mouth tray with gentle carries and optically monitored releases.

    reasoning-bench run --task four-marbles --maze shallow --robot so101 \
        --interface servo --camera-only --ball paired --seeds 0 \
        --policy examples/four_shallow.py:Policy

The wide seats can capture a second ball against the first. A short pulse
can rock the outer ball without carrying it across the lip. Increase the
duration on a repeated jam and end a pulse early when the pair separates.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import four_stagger as interior
else:
    interior = SimpleNamespace(**run_path(str(Path(__file__).with_name("four_stagger.py"))))

base = interior.rail.base


class Policy(interior.Unwedge):
    def reset(self):
        super().reset()
        self.attempts = np.zeros(4, dtype=int)
        self.pair = None

    def steer(self, rgb, proprio):
        previous = self.tilt.copy()
        # Reuse the image association, velocity estimate and ordinary goal
        # selection. The release controller below replaces the fixed pulse.
        if interior.Policy.steer(self, rgb, proprio) is None:
            return None
        target = base.limit(self.tilt, 0.020 if self.count else 0.031)
        if self.cooldown:
            self.cooldown -= 1
        elif not self.pulse:
            seat, heading = self.jam()
            self.stuck = self.stuck + 1 if seat == self.blocked and seat is not None else 0
            self.blocked = seat
            if self.stuck >= 3:
                self.pair = np.argsort(np.linalg.norm(self.position - self.goal[seat], axis=1))[:2]
                self.heading = heading
                self.pulse = min(13, 9 + 2 * self.attempts[seat])
                self.attempts[seat] += 1
                self.pulses.append((self.step, seat, heading.tolist()))
                self.stuck = 0
        if self.pulse:
            i, j = self.pair
            self.pulse -= 1
            if np.linalg.norm(self.position[i] - self.position[j]) > 0.016:
                self.pulse = 0
            else:
                target = self.heading * (0.057 if self.attempts[self.blocked] == 1 else 0.077)
            if not self.pulse:
                self.cooldown = 13
        self.tilt = previous + base.limit(target - previous, 0.0105)
        servo = base.servo
        return servo.CARRY + servo.PITCH * self.tilt[0] - servo.ROLL * self.tilt[1]
