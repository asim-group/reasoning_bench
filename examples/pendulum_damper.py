r"""Calibrated RGB feedback for the Pendulum Dock damper pair.

    reasoning-bench run --task pendulum-dock --interface servo --level 3 \
        --camera-only --seeds 96 97 --max-calls 8 \
        --policy examples/pendulum_damper.py:Policy

The first 12 mm of travel leaves the damper disengaged. Continue to
X = -10 mm before measuring lateral deflection of the red tip relative
to the blue carriage. Select one of two calibrated finishes from that
measurement. The controller assumes the 85 mm goal and the original
512 px side view. Each call emits seven joint angles, gap and duration.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import pendulum_dock as dock
else:
    dock = SimpleNamespace(**run_path(str(Path(__file__).with_name("pendulum_dock.py"))))


def offset_px(rgb):
    """Compare the two color centroids in the side image at the transfer stop."""
    if np.shape(rgb) != (512, 512, 3):
        raise ValueError("Expected 512 px Pendulum Dock side camera")
    pixels = rgb.astype(float)

    def center(x0, x1, y0, y1, *, blue=False):
        r, g, b = pixels[y0:y1, x0:x1].transpose(2, 0, 1)
        signal = np.minimum(b - g, b - r) - 12 if blue else r - 2 * g + b - 5
        weights = signal.clip(0)
        if weights.sum() < 1000:
            raise ValueError("Missing pendulum or carriage marker")
        return float((weights * (np.arange(x0, x1) + 0.5)).sum() / weights.sum())

    tip = center(250, 345, 279, 341)
    carriage = center(195, 300, 230, 263, blue=True)
    return tip - carriage


class Policy(dock.Policy):
    """Use only the target in the instruction and a single mid-transfer RGB."""

    def reset(self):
        super().reset()
        self.path.append(dock.stroke(-10, 380))
        self.offset_px = None

    def act(self, obs):
        if self.index < 3:
            action = super().act(obs)
            if self.goal != 85:
                raise ValueError("This controller is calibrated for the 85 mm target")
            return action
        if self.index == 4:
            self.offset_px = offset_px(obs.get("rgb_side"))
            x, travel, brake = (55.0242, 160, 370) if self.offset_px > 47 else (52.3687, 220, 260)
            self.path.extend(
                [
                    dock.stroke(x, travel),
                    dock.stroke(self.goal, brake),
                    dock.stroke(self.goal, 240, 54, True),
                ]
            )
        if self.index == len(self.path):
            return "stop"
        self.index += 1
        return self.path[self.index - 1].copy()
