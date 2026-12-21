"""A physical obstacle under the moving load, attached to the top of the scale."""

from math import cos, sin
from random import Random

import mujoco as mj

from . import pendulum_optics as look
from .assembly import mm

SEEDS = range(128, 160)
POSITIONS = (31, 49, 36, 45)
HEIGHT = 27.0
HALF_WIDTH = 1.5


def position(seed):
    if seed not in SEEDS:
        raise ValueError("Unknown hurdle seed")
    group = (seed - SEEDS.start) // 2
    if group < 2:
        return 41
    if group - 2 < len(POSITIONS):
        return POSITIONS[group - 2]
    return Random(f"rail-hurdle-v1:{group}").randint(30, 49)


def original(seed):
    """Use the first positive drive for the four position-only comparisons."""
    i = seed - SEEDS.start
    if 2 <= i // 2 < 2 + len(POSITIONS):
        return 64 + i % 2
    return 64 + i


def fixture(seed):
    x = position(seed)
    # The ruler is 19 mm tall. The collision surface is also the visible ridge.
    body = f"""<geom name="hurdle" type="box" pos="{mm(x, 34, 23)}"
        size="{mm(HALF_WIDTH, 8, 4)}" material="catch_latch" contype="1" conaffinity="2"/>"""
    body += look._plate(x, 25.9, 22.5, 2.9, 0.12, 2, "catch_stop")
    body += look._plate(x, 25.95, 25.5, 2.9, 0.05, 0.8, "catch_index")
    return body


def clearance(x, angle, ridge):
    """Vertical gap in mm over the strip, or None without horizontal overlap.

    Clip the four edges of the entire 24 x 84 mm rectangle to the strip,
    including its sides when the tip has already moved past the obstacle.
    """
    c, s = cos(angle), sin(angle)
    x -= ridge
    tip = x - 84 * s
    dx, dz = 12 * c, 12 * s
    if min(x, tip) - abs(dx) > HALF_WIDTH or max(x, tip) + abs(dx) < -HALF_WIDTH:
        return None
    bottom = 110 - 84 * c
    points = (
        (x - dx, 110 + dz),
        (x + dx, 110 - dz),
        (tip + dx, bottom - dz),
        (tip - dx, bottom + dz),
    )
    low = float("inf")
    for (a, b), (u, v) in zip(points, points[1:] + points[:1], strict=True):
        if abs(a) <= HALF_WIDTH:
            low = min(low, b)
        for side in (-HALF_WIDTH, HALF_WIDTH):
            if a < side < u or u < side < a:
                low = min(low, b + (v - b) * (side - a) / (u - a))
    return low - HEIGHT


class Crossing:
    """Track a full left-to-right passage with a physical contact check every tick."""

    def __init__(self, model):
        obstacle = model.geom("hurdle")
        self.geom = obstacle.id
        self.x = float(obstacle.pos[0]) * 1000
        self.closest = None
        self.crossed = False

    @classmethod
    def from_model(cls, model):
        if mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "hurdle") >= 0:
            return cls(model)
        return None

    def sample(self, t, ready):
        if self.geom in t.data.contact.geom:
            t.error = t.error or "hurdle_contact"
            return
        x, angle = t.data.qpos[:2]
        x = float(x) * 1000
        gap = clearance(x, angle, self.x)
        if gap is not None:
            self.closest = gap if self.closest is None else min(self.closest, gap)
        # Both left corners have passed the far edge. The load must have
        # swept across the strip after dwelling at the amber mark.
        if ready and x + min(0, -84 * sin(angle)) - 12 * abs(cos(angle)) > self.x + HALF_WIDTH:
            self.crossed = True

    def result(self):
        return {
            "hurdle_crossed": self.crossed,
            "min_gap_mm": None if self.closest is None else round(self.closest, 5),
        }
