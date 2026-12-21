"""Coupled rolling dynamics and simultaneous seating on a lifted bimanual tray."""

from functools import partial

import numpy as np
from marble_maze.bimanual import scene
from marble_maze.control import MarbleTrial
from marble_maze.scene import RADIUS, WALL_HEIGHT

from .layout import BUDGET, DWELL_MS, SEAT_RADIUS, SPEED_LIMIT
from .scene import xml


class FourMarblesTrial(MarbleTrial):
    _scene = staticmethod(partial(scene, build_xml=xml))
    _board_light = "pockets"

    def __init__(
        self,
        layout,
        *,
        arm=None,
        on_frame=None,
        step_limit=BUDGET,
        occlusion="none",
        camera_only=False,
    ):
        self._pockets = np.asarray(layout.pockets)
        self._occupied = np.zeros(4, dtype=bool)
        self.best_seated = 0
        super().__init__(
            layout,
            arm=arm,
            on_frame=on_frame,
            step_limit=step_limit,
            occlusion=occlusion,
            camera_only=camera_only,
        )

    def _local(self):
        # The free tray and four free spheres precede the arm joints.
        d = self.data
        centres = d.qpos[7:35].reshape(4, 7)[:, :3]
        return (centres - d.xpos[self.board]) @ d.xmat[self.board].reshape(3, 3)

    def marbles(self):
        return np.column_stack((self.local[:, :2], self.velocity)).tolist()

    def pockets(self):
        return self._pockets.tolist()

    def occupied(self):
        return self._occupied.tolist()

    def _evaluate(self, raised):
        if (
            self.local[:, 2].min() < 0
            or self.local[:, 2].max() > WALL_HEIGHT
            or np.max(np.abs(self.local[:, :2])) > 0.11
        ):
            self.reason = "marble_lost"
        elif self.lifted and self.data.qpos[2] < 0.035:
            self.reason = "lowered"
        # Socket centres are much farther apart than two acceptance radii.
        # A marble must be below the deck rolling height as well as slow.
        delta = self.local[:, None, :2] - self._pockets
        inside = np.sum(delta**2, axis=2) <= SEAT_RADIUS**2
        settled = (self.local[:, 2] < RADIUS - 0.0003) & (
            np.sum(self.velocity**2, axis=1) < SPEED_LIMIT**2
        )
        self._occupied = np.any(inside & settled[:, None], axis=0)
        count = int(self._occupied.sum())
        self.best_seated = max(self.best_seated, count)
        self.dwell = self.dwell + 1 if raised and count == 4 else 0
        if not self.done and self.dwell >= DWELL_MS:
            self.reason = "success"

    def _metrics(self):
        return {
            "seated": int(self._occupied.sum()),
            "best_seated": self.best_seated,
        }
