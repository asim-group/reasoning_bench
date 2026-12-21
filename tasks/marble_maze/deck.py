"""Suppress internal edges of a coplanar deck for a single spherical marble."""

import mujoco as mj
import numpy as np


class UnionDeck:
    """Choose one supporting face above solid material and keep all rims over void.

    The face directly under the sphere centre is a closest point of the union.
    A neighbouring box may otherwise generate an extra, oblique contact on a
    buried edge. Keep MuJoCo's own sphere/box solver and material parameters.
    No process-wide callback, added force, velocity or position correction.
    """

    def __init__(self, model):
        self.model = m = model
        self.ids = ids = np.array([i for i in range(m.ngeom) if m.geom(i).name.startswith("deck_")])
        ball = m.geom("marble").id
        if (
            len(ids) < 2
            or m.npair
            or m.geom_type[ball] != mj.mjtGeom.mjGEOM_SPHERE
            or not np.all(m.geom_bodyid[ids] == m.geom_bodyid[ids[0]])
            or not np.all(m.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX)
            or not np.all(m.geom_quat[ids] == (1, 0, 0, 0))
            or not np.allclose(m.geom_pos[ids, 2] + m.geom_size[ids, 2], 0, atol=1e-12)
            or not np.all(m.geom_contype[ids] == 1)
            or not np.all(m.geom_conaffinity[ids] == 2)
            or np.flatnonzero((m.geom_contype & 2) | (m.geom_conaffinity & 1)).tolist() != [ball]
        ):
            raise ValueError("Union deck requires coplanar boxes colliding only with one marble")
        self.center = m.geom_pos[ids, :2]
        self.half = m.geom_size[ids, :2] + 1e-12
        self.owner = None

    def select(self, position):
        """Only change the per-trial collision masks when the supporting face changes."""
        xy = position[:2]
        if position[2] > 0:
            i = self.owner
            if i is not None and np.all(abs(xy - self.center[i]) <= self.half[i]):
                return
            faces = np.flatnonzero(np.all(abs(xy - self.center) <= self.half, axis=1))
            if len(faces):
                self.owner = int(faces[0])
                m = self.model
                m.geom_contype[self.ids] = m.geom_conaffinity[self.ids] = 0
                face = self.ids[self.owner]
                m.geom_contype[face], m.geom_conaffinity[face] = 1, 2
                return
        # A hole or narrow groove can support the marble on several true
        # edges at once. Preserve all those contacts, including below the top.
        self.restore()

    def restore(self):
        if self.owner is not None:
            self.model.geom_contype[self.ids] = 1
            self.model.geom_conaffinity[self.ids] = 2
            self.owner = None


class MovingDeck(UnionDeck):
    """Compute the new projection after each solver substep, before mj_forward."""

    def __init__(self, trial):
        super().__init__(trial.model)
        m = trial.model
        if (
            m.geom_bodyid[self.ids[0]] != trial.board
            or m.jnt_bodyid[0] != trial.board
            or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
        ):
            raise ValueError("Expected the first free joint on the tray")
        self.data = trial.data
        self.ball = trial.ball_xyz
        self.rotation = np.empty(9)
        self.update()
        mj.mj_forward(m, self.data)

    def update(self):
        q = self.data.qpos
        mj.mju_quat2Mat(self.rotation, q[3:7])
        self.select(self.rotation.reshape(3, 3).T @ (q[self.ball] - q[:3]))
