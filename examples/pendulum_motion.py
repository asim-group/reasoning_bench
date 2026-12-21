r"""Optical velocity and terminal deflection control for direct Panda joints.

    reasoning-bench run --task pendulum-dock --interface servo --level 3 \
        --camera-only --motion-pair --seeds 0 1 --max-calls 8 \
        --policy examples/pendulum_motion.py:Policy

The marker displacement over the last 40 ms of the common probe cancels
static camera translation. The short-period loads have similar speeds.
Observe their braking deflection relative to the teal target after another
fixed stroke. Calibration uses the 512 px lens, 85 and 105 mm targets and
50 ms settle. The displacement fit is local to this spring-free fixture.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import pendulum_adaptive as adaptive
else:
    adaptive = SimpleNamespace(**run_path(str(Path(__file__).with_name("pendulum_adaptive.py"))))


def center(frame, target=False, braking=False):
    """Measure red band or teal goal using color differences in the side view."""
    if np.shape(frame) != (512, 512, 3):
        raise ValueError("Expected 512 px side image from --motion-pair")
    lo, hi = (285, 390) if target or braking else (120, 210)
    rows = slice(340, 369) if target else slice(301, 342)
    r, g, b = frame[rows, lo:hi].astype(float).transpose(2, 0, 1)
    # Gray and the warm backdrop contribute little to the red opponent
    # channel, so we keep fractional coverage at the edges of the band.
    weights = (np.minimum(g - r, b - r) - 12 if target else r - 2 * g + b - 5).clip(0)
    if weights.sum() < 1000:
        raise ValueError("Missing optical marker")
    return float((weights * (np.arange(lo, hi) + 0.5)).sum() / weights.sum())


class Policy(adaptive.dock.Policy):
    def reset(self):
        super().reset()
        self.motion_px = self.estimate_mm = self.brake_lead = self.branch = None

    def act(self, obs):
        stroke = adaptive.dock.stroke
        if self.index == 3:
            if obs.get("side_history_ms") != 40:
                raise ValueError("Use --motion-pair for the 40 ms side history")
            before = center(obs.get("rgb_side_earlier"))
            self.motion_px = center(obs.get("rgb_side")) - before
            if not 4 < self.motion_px < 17:
                raise ValueError("Invalid pendulum probe motion")
            self.short = self.motion_px > 10
            if self.short:
                self.path.append(stroke(self.goal - 6, 690))
            else:
                # Least squares on the four long-period development inserts.
                # Quantize to the one-millimetre insert grid of this fixture.
                self.estimate_mm = float(np.clip(round(118.305 - 7.893 * self.motion_px), 60, 69))
                self.branch = adaptive.timing(self.estimate_mm, self.goal)
                main, offset, end = self.branch
                self.path.extend(
                    [
                        stroke(self.goal - offset, main),
                        stroke(self.goal, end),
                        stroke(self.goal, 240, 54, True),
                    ]
                )
            self.index += 1
            return self.path[3].copy()
        if self.index == 4 and self.short:
            rgb = obs.get("rgb_side")
            relative = center(rgb, braking=True) - center(rgb, target=True)
            # Convert band-to-target distance back to the calibrated
            # terminal lead feature of pendulum_registered.Visual.
            self.brake_lead = 0.82 * (relative + 6 * 1.0604) - 0.27
            lead = self.brake_lead + 0.025 * (self.goal - 85)
            correction = float(np.clip(1.15 - 0.65 * lead, -0.5, 1.9))
            end = 10 * round(float(np.clip(184 - 11 * lead, 150, 210)) / 10)
            target = self.goal + correction
            self.branch = (690, 6 + correction, end)
            self.path.extend([stroke(target, end), stroke(target, 240, 54, True)])
        return super().act(obs)
