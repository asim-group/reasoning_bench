"""Per-marble collision masks for the coplanar faces on a Four Marbles tray."""

import mujoco as mj
import numpy as np


class UnionDeck:
    """Filter buried edges on flat slabs without filtering the sloping sockets.

    Each ball keeps type 2 for sockets, walls and other balls, and gains one
    private type bit for the deck. A flat box accepts just the bits of the
    balls it supports. Over an opening keep every deck edge for that ball.
    Only the supplied trial model is affected. Its solver and materials are
    unchanged, and no global callback or correction to motion is used.
    """

    def __init__(self, model):
        self.model = m = model
        self.ids = ids = np.array(
            [i for i in range(m.ngeom) if m.geom(i).name.startswith("deck_")], dtype=int
        )
        self.balls = balls = np.array([m.geom(f"marble_{i}").id for i in range(4)])
        self.bits = np.array([4, 8, 16, 32], dtype=np.int32)
        if (
            len(ids) < 2
            or m.npair
            or not np.all(m.geom_bodyid[ids] == m.geom_bodyid[ids[0]])
            or not np.all(m.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX)
            or not np.all(m.geom_quat[ids] == (1, 0, 0, 0))
            or not np.allclose(m.geom_pos[ids, 2] + m.geom_size[ids, 2], 0, atol=1e-12)
            or not np.all(m.geom_contype[ids] == 1)
            or not np.all(m.geom_conaffinity[ids] == 2)
            or not np.all(m.geom_type[balls] == mj.mjtGeom.mjGEOM_SPHERE)
            or not np.all(m.geom_contype[balls] == 2)
            or not np.all(m.geom_conaffinity[balls] == 3)
            or np.any((m.geom_contype | m.geom_conaffinity) & self.bits.sum())
            or not np.array_equal(
                np.flatnonzero((m.geom_contype & 2) | (m.geom_conaffinity & 1)), np.sort(balls)
            )
        ):
            raise ValueError("Expected coplanar Four Marbles slabs with reserved collision bits")
        self.centers = m.geom_pos[ids, :2]
        self.half = m.geom_size[ids, :2]
        self.active = False

    def select(self, positions):
        """Project all four centers into the deck frame before the next solve."""
        margin = (self.half - abs(positions[:, None, :2] - self.centers)).min(axis=2)
        # Nine significant digits in the XML can leave sub-nanometre gaps
        # between adjoining slabs. Accept the closest slab at such a seam,
        # without expanding a lone edge into a socket.
        seam = (margin >= -1e-9).sum(axis=1) >= 2
        supported = ((margin.max(axis=1) >= -1e-12) | seam) & (positions[:, 2] > 0)
        # argmax picks one deterministic face on a shared edge. Unsupported
        # balls keep all edges, including corners with two simultaneous rims.
        masks = np.full(len(self.ids), self.bits[~supported].sum(), dtype=np.int32)
        np.bitwise_or.at(masks, margin.argmax(axis=1)[supported], self.bits[supported])
        if not self.active:
            self.model.geom_contype[self.balls] = 2 | self.bits
            self.model.geom_contype[self.ids] = 0
            self.active = True
        self.model.geom_conaffinity[self.ids] = masks

    def restore(self):
        if self.active:
            self.model.geom_contype[self.balls] = 2
            self.model.geom_contype[self.ids] = 1
            self.model.geom_conaffinity[self.ids] = 2
            self.active = False


class MovingDeck(UnionDeck):
    """Update after each integration step and before mj_forward."""

    def __init__(self, trial):
        super().__init__(trial.model)
        m = trial.model
        joints = np.array([m.joint(f"marble_{i}").id for i in range(4)])
        if (
            m.geom_bodyid[self.ids[0]] != trial.board
            or m.jnt_bodyid[0] != trial.board
            or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
            or not np.all(m.jnt_type[joints] == mj.mjtJoint.mjJNT_FREE)
            or not np.all(m.jnt_bodyid[joints] == m.geom_bodyid[self.balls])
            or np.any(m.geom_pos[self.balls])
        ):
            raise ValueError("Expected a free tray followed by four free centered balls")
        self.data = trial.data
        self.xyz = m.jnt_qposadr[joints, None] + np.arange(3)
        self.rotation = np.empty(9)
        self.update()
        mj.mj_forward(m, self.data)

    def update(self):
        # qpos has advanced, but xpos/xmat still describe the previous solve.
        q = self.data.qpos
        mj.mju_quat2Mat(self.rotation, q[3:7])
        self.select((q[self.xyz] - q[:3]) @ self.rotation.reshape(3, 3))
