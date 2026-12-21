r"""Calibrated visual and tactile Pendulum Dock controller for direct Panda joints.

    reasoning-bench run --task pendulum-dock --interface servo --level 3 \
        --camera-only --seeds 32 33 --max-calls 8 \
        --policy examples/pendulum_adaptive.py:Policy

The first three commands match pendulum_dock.py. Calibration requires the
512 px MuJoCo side image, fixed 31.5 degree lens, unchanged workbench lighting,
and both pad loads at the end of the 12 mm probe. In this fixture even one
pixel of lateral camera error can change the selected braking pulse.

Offline, measure the marker and pad response on inserts at 15–24 and 60–69 mm.
Fit the stroke timings below on known inserts at 15, 19, 24, 60, 64 and 69 mm,
using rail targets of 60, 85 and 105 mm. For each combination, vary the main
stroke's endpoint and duration until the pair of residual angle and angular
rate is small. Repeat after shortening the final correction by 20 ms. The
resulting smooth approximations are specific to the servo and 50 ms settles.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import pendulum_dock as dock
else:
    dock = SimpleNamespace(**run_path(str(Path(__file__).with_name("pendulum_dock.py"))))


def measured(obs, *, coarse=False):
    """Estimate the insert depth from the apparent lead of the pendulum marker."""
    image = obs.get("rgb_side")
    if np.shape(image) != (512, 512, 3):
        raise ValueError("Use the 512 x 512 Pendulum Dock side camera")
    r, g, _ = image[305:341, 120:210].astype(float).transpose(2, 0, 1)
    weights = (r - g).clip(0)
    if weights.sum() < 1000:
        raise ValueError("Missing colored pendulum marker")
    x = np.arange(120, 210) + 0.5
    scale = 2 * 856 * np.tan(np.deg2rad(31.5) / 2) / 512
    # Pixel coordinates are relative to the principal point. The nominal
    # wrist X after the common probe is -87.89 mm.
    lead = float(((x - 256) * weights).sum() / weights.sum() * scale + 87.89)
    if lead > 7:
        # The short-period response has a maximum near 18 mm. The same
        # lead can occur on either side. Use the pad imbalance for the sign.
        left, right = obs["pad_history"][-1]["normal_n"]
        if coarse:
            left, right = round(left, 1), round(right, 1)
        sign = -1 if right - left > 0.310 else 1
        u = sign * np.sqrt(max(0, (11.86 - lead) / 0.019))
        depth = np.clip(18 + u, 15, 24)
    else:
        u = (0.15 - np.sqrt(max(0.001, 0.0225 - 0.0104 * (2.5 - lead)))) / 0.0052
        depth = np.clip(60 + u, 60, 69)
    return lead, float(depth)


def timing(depth, goal):
    """Fit the two stroke durations to the 10 ms trajectory clock."""
    dx = goal - 85
    if depth > 30:
        u = depth - 64
        main = 784.7 + 6.05 * u + 0.16 * dx
        offset = -35.91 + 0.18 * u - 0.14 * dx
        brake = 130
        delta_main = 13.1
        delta_offset = 3.64 + 0.021 * dx - 0.065 * u
    else:
        u = depth - 19
        main = 688.8 + 0.95 * u + 0.375 * u * u + 0.093 * dx
        offset = 6.16 + 0.222 * u - 0.008 * dx
        brake = 160
        delta_main = 5.62 + 0.095 * u
        delta_offset = -0.13
    # Trade a slightly different braking duration against the rounding
    # error of the main stroke, keeping enough time to withdraw and settle.
    options = []
    for k in (-2, -1, 0, 1, 2):
        travel = round((main + 0.5 * delta_main * k) / 10) * 10
        end = brake - 10 * k
        if travel + end > 960:
            continue
        loss = abs(travel - main - 0.5 * delta_main * k) + 0.20 * abs(k)
        options.append((loss, travel, float(offset + 0.5 * delta_offset * k), end))
    return min(options)[1:]


class Policy(dock.Policy):
    """Retarget the corrective stroke after seeing the probe response."""

    coarse = False

    def reset(self):
        super().reset()
        self.estimate_mm = None
        self.branch = None

    def act(self, obs):
        if self.index != 3:
            return super().act(obs)
        self.lead_mm, self.estimate_mm = measured(obs, coarse=self.coarse)
        self.short = self.lead_mm > 7
        self.branch = timing(self.estimate_mm, self.goal)
        main, offset, end = self.branch
        self.path.extend(
            [
                dock.stroke(self.goal - offset, main),
                dock.stroke(self.goal, end),
                dock.stroke(self.goal, 240, 54, True),
            ]
        )
        self.index += 1
        return self.path[3].copy()


class CoarsePads(Policy):
    """Control rounding each normal force to 0.1 N before the comparison."""

    coarse = True
