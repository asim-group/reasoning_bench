"""Balance policy views. Only visible geometry, markings and poses go to Blender."""

from math import atan, degrees
from pathlib import Path

import mujoco as mj
import numpy as np
from marble_maze.cycles import SEED, WIDTH, BlenderCamera

from reasoning_bench.meshes import ARM_GROUP
from reasoning_bench.studio import geometry, print_textures


class BalanceCamera(BlenderCamera):
    worker = Path(__file__).with_name("cycles_worker.py")

    def __init__(self, trial, *, lens=None):
        super().__init__(trial)
        self.lens = trial.renderer == "cycles-lens" if lens is None else lens
        # The orthographic view matches the existing MuJoCo group filter.
        # The perspective view includes the moving hand and its shadows.
        self.items = geometry(trial.model)
        self.ids = [
            i
            for i, item in enumerate(self.items)
            if item["rgba"][3] and (self.lens or trial.model.geom_group[i] != ARM_GROUP)
        ]

    def description(self, trial):
        m, d = trial.model, trial.data
        top = d.camera("top")
        scale = float(m.camera("top").fovy[0])
        position, rotation = top.xpos, top.xmat
        distance = 1.04
        if self.lens:
            # The fixed mount includes the wrist, which can partially obscure the dial.
            position = np.array((0, -1.03, 0.62))
            back = position - (0, 0.05, 0.15)
            distance = float(np.linalg.norm(back))
            back /= distance
            right = np.array((1, 0, 0))
            rotation = np.column_stack((right, np.cross(back, right), back))
        return {
            "objects": [self.items[i] for i in self.ids],
            "prints": print_textures(m),
            "top": {
                "pos": position.tolist(),
                "mat": rotation.ravel().tolist(),
                "fovy": degrees(2 * atan(0.5 * 0.756 / distance)),
            },
            "focus_m": distance,
            "ortho_m": None if self.lens else scale,
            "width": WIDTH,
            "samples": 24,
            "seed": SEED,
        }

    def snapshot(self, trial):
        return self.transforms(trial.data)

    def transforms(self, d):
        poses = np.empty((len(self.ids), 7))
        poses[:, :3] = d.geom_xpos[self.ids]
        for quat, i in zip(poses[:, 3:], self.ids, strict=True):
            mj.mju_mat2Quat(quat, d.geom_xmat[i])
        return poses.tolist()
