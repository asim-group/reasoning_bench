"""Soft overhead light and rotation-invariant imaging of uniform spherical shells."""

import mujoco as mj
import numpy as np
from marble_maze.optics import matte_arms

from . import optics


def configure(trial):
    """Keep the original orthographic camera. Change only OpenGL quality and finishes."""
    optics.configure(trial)
    m = trial.model
    # Finer silhouettes and smooth normals even at the edge of a 23 px ball.
    m.vis.quality.numslices, m.vis.quality.numstacks = 64, 32
    m.material("enamel").rgba[:3] = (0.872, 0.247, 0.048)
    m.material("enamel").specular[0] = 0.72
    m.material("enamel").shininess[0] = 0.39
    m.material("deck").rgba[:3] = (0.853, 0.848, 0.804)
    m.material("teal").rgba[:3] = (0.061, 0.409, 0.423)
    m.material("teal").specular[0] = 0.56
    m.material("teal").shininess[0] = 0.48
    m.material("brass").rgba[:3] = (0.733, 0.554, 0.242)
    m.material("brass").specular[0] = 0.47
    m.light_diffuse[0] = (0.345, 0.333, 0.315)
    m.light_specular[0] = (0.43, 0.42, 0.41)
    m.light_specular[1] = (0.225, 0.218, 0.194)
    m.light_specular[2] = (0.128, 0.137, 0.148)
    m.light_diffuse[3] = (0.213, 0.21, 0.204)
    m.light_diffuse[4] = (0.196, 0.212, 0.226)


def _balls(model, scene):
    """Identify only the four untextured enamel spheres in the visual scene."""
    material = model.material("enamel")
    balls = [
        g
        for g in scene.geoms[: scene.ngeom]
        if g.objtype == mj.mjtObj.mjOBJ_GEOM
        and g.matid == material.id
        and g.type == mj.mjtGeom.mjGEOM_SPHERE
    ]
    if len(balls) != 4 or (material.texid >= 0).any():
        raise ValueError("Diffuse requires four untextured enamel spheres")
    return balls


def _footprint(frame):
    # A symmetric detector footprint of sigma 0.58 px. Use the same filter
    # for the entire sensor, including its outermost row and column.
    padded = np.pad(frame.astype(np.uint16), ((1, 1), (1, 1), (0, 0)), mode="edge")
    rows = padded[:-2] + 4 * padded[1:-1] + padded[2:]
    return ((rows[:, :-2] + 4 * rows[:, 1:-1] + rows[:, 2:] + 18) // 36).astype(np.uint8)


def image(trial):
    """Capture one instant. No pattern, velocity or per-ball information is exposed."""
    renderer = trial.cameras.top_scene(trial.data)
    scene = renderer.scene
    matte_arms(trial.model, scene)
    balls = _balls(trial.model, scene)
    rotations = [g.mat.copy() for g in balls]
    (key,) = (lamp for lamp in scene.lights[: scene.nlight] if lamp.castshadow)
    position, direction = key.pos.copy(), key.dir.copy()
    frame = np.zeros((renderer.height, renderer.width, 3), dtype=np.uint16)
    try:
        # OpenGL rotates a tessellated mesh with the sphere. A uniform sphere
        # has no visible orientation, so fix only the copied render matrices.
        for g in balls:
            g.mat[:] = np.eye(3)
        for ray in _RAYS:
            key.pos[:] = -0.8 * ray
            key.dir[:] = ray / np.linalg.norm(ray)
            frame += renderer.render()
    finally:
        for g, rotation in zip(balls, rotations, strict=True):
            g.mat[:] = rotation
        key.pos[:] = position
        key.dir[:] = direction
    return _footprint((frame + len(_RAYS) // 2) // len(_RAYS))


# Sixteen opposed samples across a 96 × 264 mm rectangular diffuser.
# The shorter side runs across the handles to limit oblique arm shadows.
_RAYS = (0, -0.33, -1) + np.column_stack(
    (
        np.arange(-15, 16, 2),
        [-5, 9, -15, 3, 13, -7, 1, -11, 11, -1, 7, -13, -3, 15, -9, 5],
        np.zeros(16),
    )
) * (0.00375, 0.0103125, 0)
