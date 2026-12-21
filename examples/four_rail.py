r"""Three-corner optical registration for Four Marbles with visible SO-101 arms.

    reasoning-bench run --task four-marbles --robot so101 --track servo \
        --camera-only --camera skylight --seeds 0 --policy examples/four_rail.py:Policy

The upper-left fastener disappears behind the arm during pickup. In the
calibrated orthographic view the four fasteners project to a parallelogram,
so the remaining three determine the tray frame. Every other stage uses
the original RGB controller.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import four_servo as base
else:
    base = SimpleNamespace(**run_path(str(Path(__file__).with_name("four_servo.py"))))


def three_corners(rgb):
    """Measure the two visible edges and a diagonal directly from the image."""
    caps = []
    for y, x in ((103, 537), (537, 103), (537, 537)):
        # Tall windows allow the tray to translate during the lift. The
        # narrow X extent excludes the gold shells beside the right rail.
        patch = rgb[y - 12 : y + 12, x - 7 : x + 7]
        r, g, b = patch[:, :, :3].astype(np.int16).transpose(2, 0, 1)
        yy, xx = np.nonzero((r - b > 55) & (b >= 45) & (g - b > 24) & (g > 75))
        if not 16 <= len(xx) <= 90:
            raise ValueError(f"Unreliable Four Marbles fastener near ({x}, {y})")
        caps.append((xx.mean() + x - 6.5, yy.mean() + y - 11.5))
    top_right, bottom_left, bottom_right = np.array(caps)
    edges = np.column_stack((bottom_right - bottom_left, top_right - bottom_right))
    center = (bottom_left + top_right) / 2
    return center, 0.227 * np.linalg.inv(edges)


class Policy(base.Policy):
    """Reuse the joint sequence, tracking, steering and braking without changes."""

    projection = staticmethod(three_corners)
