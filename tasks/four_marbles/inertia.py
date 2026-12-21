"""Equal-mass, equal-radius solid and shell pairs for the direct-joint tray."""

import hashlib

import mujoco as mj
import numpy as np
from marble_maze.scene import RADIUS

# Same 1.2 mm wall as the single-marble shell. Equal mass requires a denser
# material in the shell, with the same outer finish and contact properties.
INNER_RATIO = 0.8
SHELLS = {"diagonal": (0, 2), "opposite": (1, 3)}


def set_inertias(model, pattern):
    """Replace two isotropic solid tensors before the first simulation step."""
    if pattern not in SHELLS:
        raise ValueError("Expected diagonal or opposite shell placement")
    bodies = np.array([model.body(f"ball_{i}").id for i in range(4)])
    shapes = np.array([model.geom(f"marble_{i}").id for i in range(4)])
    solid = 0.4 * 0.003 * RADIUS**2
    if (
        not np.array_equal(model.geom_bodyid[shapes], bodies)
        or not np.all(model.geom_type[shapes] == mj.mjtGeom.mjGEOM_SPHERE)
        or np.any(model.geom_size[shapes, 0] != RADIUS)
        or np.any(model.body_mass[bodies] != 0.003)
        or np.any(model.body_ipos[bodies] != model.geom_pos[shapes])
        or not np.allclose(model.body_inertia[bodies], solid, atol=0, rtol=1e-12)
    ):
        raise ValueError("Expected four unchanged, centered 3 g solid marbles")
    selected = bodies[list(SHELLS[pattern])]
    model.body_inertia[selected] = solid * (1 - INNER_RATIO**5) / (1 - INNER_RATIO**3)
    # Refresh the compiled inverse weights. Use scratch data so mj_setConst
    # cannot reset the initial SO-101 joint positions or servo commands.
    mj.mj_setConst(model, mj.MjData(model))


def configure(trial, pattern):
    """Configure one freshly built trial. The caller supplies the same layout for both twins."""
    if trial.steps or trial.data.time or trial.exposures:
        raise ValueError("Select inertia before motion or observation")
    set_inertias(trial.model, pattern)
    mj.mj_forward(trial.model, trial.data)
    setup = f"four-inertia-v1/{pattern}/{SHELLS[pattern]}/{INNER_RATIO}/{trial.scene_hash}"
    trial.scene_hash = hashlib.sha256(setup.encode()).hexdigest()
