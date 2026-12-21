"""Escapement's fixed inspection lens and 184 × 160 mm overhead panel."""

import mujoco as mj
import numpy as np

from .optics import _DIRECTIONS, matte_arms

WIDTH = 960
EYE = (0.0, -0.105, 0.791)
TARGET = (0.0, 0.004, 0.030)
# Scale the same deterministic 16 strata as the original 64 mm square panel.
_RAYS = (0.114, 0.042, -1.0) + _DIRECTIONS * (184, 160, 0) / 64


def configure(trial):
    """Apply after perspective() on a fresh trial. Retain the 32.5° FOV."""
    m = trial.model
    if (
        not trial.grooves
        or not trial.turnstile
        or trial.lighting is not None
        or trial.renderer is not None
        or mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "cover_0") >= 0
    ):
        name = "Skylight" if trial.camera == "skylight" else "Inspection"
        raise ValueError(
            f"{name} requires uncovered Escapement with default rendering and lighting"
        )
    trial.cameras.width = trial.cameras.height = WIDTH
    back = np.subtract(EYE, TARGET)
    back /= np.linalg.norm(back)
    right = (1.0, 0.0, 0.0)
    axes = np.column_stack((right, np.cross(back, right), back))
    camera = m.camera("top")
    camera.pos[:] = EYE
    mj.mju_mat2Quat(camera.quat, axes.ravel())
    m.light_diffuse[0] = (0.355, 0.338, 0.323)
    m.light_specular[0] = (0.28, 0.27, 0.25)
    m.light_diffuse[1] = (0.214, 0.204, 0.19)
    m.light_specular[1] = (0.45, 0.42, 0.38)
    m.vis.headlight.ambient[:] = (0.175, 0.183, 0.196)
    m.vis.headlight.specular[:] = (0.013, 0.014, 0.017)
    m.light_diffuse[3] = (0.223, 0.212, 0.193)
    m.light_diffuse[4] = (0.21, 0.223, 0.248)
    m.material("oak").rgba[:3] = 0.93
    m.material("steel").specular[0] = 0.67
    m.material("steel").shininess[0] = 0.61
    m.material("slate").specular[0] = 0.19
    m.material("brass").specular[0] = 0.49
    mj.mj_camlight(m, trial.data)


def image(trial, *, rays=_RAYS):
    """Average clipped OpenGL exposures at one frozen pose, without stepping."""
    renderer = trial.cameras.top_scene(trial.data)
    scene = renderer.scene
    matte_arms(trial.model, scene)
    (sun,) = (light for light in scene.lights[: scene.nlight] if light.castshadow)
    position, direction = sun.pos.copy(), sun.dir.copy()
    frame = np.zeros((WIDTH, WIDTH, 3), dtype=np.uint16)
    try:
        for ray in rays:
            sun.dir[:] = ray / np.linalg.norm(ray)
            sun.pos[:] = -0.80 * ray
            frame += renderer.render()
    finally:
        sun.pos[:] = position
        sun.dir[:] = direction
    n = len(rays)
    return ((frame + n // 2) // n).astype(np.uint8)
