"""Predict fast sphere impacts on the Deflect tray at the 1 kHz servo cadence."""

from itertools import combinations

import mujoco as mj
import numpy as np

WINDOW_MS = 16
MIN_APPROACH = 0.020 / 1000  # metres per 1 ms sample
NEAR_GAP = 0.0002
LOOKAHEAD_MS = 2


def _rotation(quat):
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _boxes(m, board):
    """Compile the oriented guard and rail boxes once in the carriage frame."""
    guards = [i for i in range(m.ngeom) if m.geom(i).name.startswith("guard_")]
    walls = [i for i in range(m.ngeom) if m.geom(i).name.startswith("wall_")]
    if len(guards) != 6 or len(walls) != 4:
        raise ValueError("Expected two three-piece guards and four outer rails")
    axes, centers, sizes = [], [], []
    for i in guards + walls:
        if m.geom_type[i] != mj.mjtGeom.mjGEOM_BOX or m.geom_margin[i] or m.geom_gap[i]:
            raise ValueError("Expected physical boxes with no contact margin")
        body = m.geom_bodyid[i]
        center = m.geom_pos[i]
        rotation = _rotation(m.geom_quat[i])
        if body != board:
            if m.body_parentid[body] != board or m.body_jntnum[body]:
                raise ValueError("A guard must be fixed to the tray")
            mount = _rotation(m.body_quat[body])
            center = m.body_pos[body] + mount @ center
            rotation = mount @ rotation
        axes.append(rotation)
        centers.append(center @ rotation)
        sizes.append(m.geom_size[i])
    return np.hstack(axes), np.asarray(centers), np.asarray(sizes)


class ImpactWindow:
    """Request finer integration for new fast approaches without moving the system.

    Call sample exactly once just before each 1 ms interval, after the previous
    interval has updated trial.local. The four sphere centers are tray-relative.
    Each guard face, rail and sphere pair has independent approach history.
    A second encounter may extend the window. Slow resting contacts cannot.
    Flat slabs and pocket facets are outside the scope of this predictor.
    """

    def __init__(self, trial):
        if not getattr(trial, "guarded", False) or trial.local.shape != (4, 3):
            raise ValueError("Impact windows require Four Marbles Deflect")
        m = trial.model
        self._axes, self._centers, self._sizes = _boxes(m, trial.board)
        balls = [m.geom(f"marble_{i}").id for i in range(4)]
        if (
            not np.all(m.geom_type[balls] == mj.mjtGeom.mjGEOM_SPHERE)
            or np.any(m.geom_pos[balls])
            or np.any(m.geom_margin[balls])
            or np.any(m.geom_gap[balls])
        ):
            raise ValueError("Expected centered spherical marbles with zero contact margins")
        # A single matrix multiplication forms all six relative vectors.
        pairs = np.array(list(combinations(range(4), 2)))
        identity = np.eye(4)
        self._pairs = identity[pairs[:, 0]] - identity[pairs[:, 1]]
        radii = m.geom_size[balls, 0]
        self._radii = np.r_[np.repeat(radii, len(self._centers)), radii[pairs].sum(axis=1)]
        self._offsets = np.empty((len(self._radii), 3))
        self._previous = self._distances(trial.local)
        self._near = np.zeros(len(self._radii), dtype=bool)
        self.samples = self.refined_ms = self.triggers = self._until = 0

    def _distances(self, xyz):
        # Distance from a point to the nearest point of each oriented box.
        # Use all three coordinates at corners and when a marble leaves the deck.
        offsets = self._offsets
        boxes = offsets[:-6].reshape(4, -1, 3)
        np.matmul(xyz, self._axes, out=boxes.reshape(4, -1))
        boxes -= self._centers
        np.abs(boxes, out=boxes)
        boxes -= self._sizes
        np.maximum(boxes, 0, out=boxes)
        np.matmul(self._pairs, xyz, out=offsets[-6:])
        return np.sqrt(np.einsum("ij,ij->i", offsets, offsets)) - self._radii

    def sample(self, trial) -> bool:
        gaps = self._distances(trial.local)
        approach = self._previous - gaps
        self._previous = gaps
        # The rolling estimate uses the preceding millisecond of relative
        # motion. The wider lookahead keeps rapid approaches from skipping
        # the near band. A new overlap is also useful to catch a late onset.
        near = (approach > MIN_APPROACH) & (gaps < np.maximum(NEAR_GAP, LOOKAHEAD_MS * approach))
        if (near & ~self._near).any():
            self._until = self.samples + WINDOW_MS
            self.triggers += 1
        self._near = near
        active = self.samples < self._until
        self.samples += 1
        self.refined_ms += int(active)
        return active
