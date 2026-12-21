"""Fixed overhead lighting for the joint-controlled four-pocket tray."""

import mujoco as mj
import numpy as np
from marble_maze.optics import matte_arms

from reasoning_bench.meshes import ARM_GROUP


def _directions():
    # A 122 × 177 mm apparent ellipse centred at (-15.2, 267.2, 800) mm.
    # Stay near the centreline to keep either arm from shading a whole pocket.
    ring = np.arange(8)
    phase = ring * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt((ring + 0.5) / len(ring))
    offsets = radius[:, None] * np.column_stack(
        (0.061 * np.cos(phase), 0.0885 * np.sin(phase), np.zeros_like(phase))
    )
    return (0.019, -0.334, -1.0) + np.vstack((offsets, -offsets)) / 0.80


_RAYS = _directions()


def configure(trial):
    """Retain the servo camera's 335 mm square field and reveal the SO-101 meshes."""
    m = trial.model
    trial.cameras.options.geomgroup[ARM_GROUP] = 1
    # The servo camera already supplies oak, ivory and a directional key.
    # Balance the fill lights against the sloping facets of the teal inserts.
    m.vis.headlight.ambient[:] = (0.203, 0.208, 0.213)
    m.light_diffuse[0] = (0.342, 0.317, 0.291)
    m.light_specular[0] = (0.38, 0.364, 0.35)
    m.light_diffuse[1] = (0.168, 0.163, 0.161)
    m.light_specular[1] = (0.315, 0.308, 0.267)
    m.light_diffuse[3] = (0.223, 0.217, 0.202)
    m.light_diffuse[4] = (0.219, 0.226, 0.237)
    m.material("oak").rgba[:3] = 0.92
    m.material("deck").rgba[:3] = (0.864, 0.839, 0.781)
    m.material("ink").specular[0] = 0.15
    m.material("teal").rgba[:3] = (0.058, 0.405, 0.394)
    m.material("teal").specular[0] = 0.71
    m.material("teal").shininess[0] = 0.61
    m.material("brass").rgba[:3] = (0.685, 0.526, 0.229)
    m.material("brass").specular[0] = 0.57
    m.material("brass").shininess[0] = 0.56
    m.material("enamel").rgba[:3] = (0.893, 0.264, 0.040)
    m.material("enamel").specular[0] = 0.84
    m.material("enamel").shininess[0] = 0.46
    mj.mj_camlight(m, trial.data)


def image(trial):
    """Integrate 16 deterministic OpenGL samples into one exposure at one pose."""
    renderer = trial.cameras.top_scene(trial.data)
    scene = renderer.scene
    matte_arms(trial.model, scene)
    (key,) = (lamp for lamp in scene.lights[: scene.nlight] if lamp.castshadow)
    position, direction = key.pos.copy(), key.dir.copy()
    frame = np.zeros((renderer.height, renderer.width, 3), dtype=np.uint16)
    try:
        for ray in _RAYS:
            key.pos[:] = -0.80 * ray
            key.dir[:] = ray / np.linalg.norm(ray)
            frame += renderer.render()
    finally:
        key.pos[:] = position
        key.dir[:] = direction
    n = len(_RAYS)
    return ((frame + n // 2) // n).astype(np.uint8)
