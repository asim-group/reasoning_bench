"""Overhead lighting and materials for camera-only Marble Maze trials."""

from functools import cache

import numpy as np

# Stratify both axes of a 64 mm square overhead panel. Reuse the same
# directions on every frame so sampling noise cannot masquerade as motion.
_STRATA = (np.arange(16) + 0.5) / 8 - 1
_PERMUTATION = [5, 13, 1, 9, 15, 3, 11, 7, 8, 4, 12, 0, 6, 14, 2, 10]
_DIRECTIONS = 0.04 * np.column_stack((_STRATA, _STRATA[_PERMUTATION], np.zeros(16)))


def panel(renderer):
    """Approximate soft shadows at one fixed simulation instant.

    Average the rendered RGB values from 16 directions. MuJoCo's OpenGL
    backend clips each sample before readback, so this is not HDR integration.
    """
    scene = renderer.scene
    lights = [light for light in scene.lights[: scene.nlight] if light.castshadow]
    if len(lights) != 1:
        raise ValueError("Panel lighting expects one shadow-casting light")
    light = lights[0]
    position, direction = light.pos.copy(), light.dir.copy()
    axis = direction / -direction[2]
    frame = np.zeros((renderer.height, renderer.width, 3), dtype=np.uint16)
    try:
        for offset in _DIRECTIONS:
            ray = axis + offset
            light.dir[:] = ray / np.linalg.norm(ray)
            light.pos[:] = position - 0.80 * offset
            frame += renderer.render()
    finally:
        light.pos[:] = position
        light.dir[:] = direction
    n = len(_DIRECTIONS)
    return ((frame + n // 2) // n).astype(np.uint8)


@cache
def _oak():
    """Make one seamless worktop grain, independent of the maze and episode."""
    rng = np.random.default_rng(42)
    y, x = np.mgrid[:512, :512] * (2 * np.pi / 512)
    grain = y + 0.026 * np.sin(2 * x + 3 * y) + 0.012 * np.sin(3 * x - 7 * y)
    rings = 12 * grain + 0.64 * np.cos(x - 5 * grain)
    shade = 3 * np.cos(rings) + 2 * np.sin(3 * rings)
    fibres = np.floor(512 * grain / (2 * np.pi)).astype(int) % 512
    shade += rng.normal(0, 4, 512)[fibres] + rng.normal(0, 1.8, x.shape)
    shade -= 10 * np.maximum(0, np.cos(38 * grain + 1.6 * np.sin(rings) - x)) ** 10
    return (np.array([153, 127, 99]) + shade[..., None]).astype(np.uint8)


def _surface(model, name, rgb, specular, gloss):
    material = model.material(name)
    material.rgba[:3] = rgb
    material.specular[0] = specular
    material.shininess[0] = gloss


def configure(model):
    """Set up this trial's compiled model before forwarding or creating a renderer."""
    # Keep one short contact shadow. A 15 mm rail projects about 2.3 mm
    # onto a level deck, less than the clearance on either side of the ball.
    model.light_castshadow[:2] = (True, False)
    key = np.array([0.125, 0.09, -1.0])
    model.light_dir[0] = key / np.linalg.norm(key)
    model.light_pos[0] = (-0.10, -0.072, 0.82)
    model.vis.map.shadowclip = 0.26 / model.stat.extent
    model.vis.headlight.ambient[:] = (0.21, 0.22, 0.24)
    model.vis.headlight.diffuse[:] = (0.06, 0.06, 0.06)
    model.vis.headlight.specular[:] = (0.02, 0.02, 0.02)
    model.light_diffuse[:5] = (
        (0.22, 0.21, 0.20),
        (0.31, 0.30, 0.28),
        (0.10, 0.12, 0.14),
        (0.25, 0.24, 0.22),
        (0.26, 0.27, 0.30),
    )
    model.light_specular[:5] = (
        (0.05, 0.05, 0.05),
        (0.69, 0.66, 0.61),
        (0.17, 0.21, 0.25),
        (0.20, 0.21, 0.22),
        (0.12, 0.14, 0.17),
    )

    # Solid enamel over matte ivory. Keep the two signal colors distinct
    # from the ball even when the light catches the top of a wall.
    _surface(model, "enamel", (0.965, 0.30, 0.035), 0.90, 0.38)
    _surface(model, "warning", (0.90, 0.085, 0.07), 0.045, 0.38)
    _surface(model, "goal", (0.025, 0.64, 0.36), 0.06, 0.36)
    _surface(model, "deck", (0.86, 0.84, 0.775), 0.02, 0.24)
    _surface(model, "dot", (0.43, 0.435, 0.40), 0.015, 0.22)
    _surface(model, "ink", (0.068, 0.111, 0.147), 0.095, 0.38)
    _surface(model, "slate", (0.112, 0.20, 0.255), 0.12, 0.38)
    _surface(model, "teal", (0.03, 0.55, 0.52), 0.28, 0.38)
    _surface(model, "brass", (0.68, 0.47, 0.225), 0.38, 0.38)
    _surface(model, "steel", (0.72, 0.78, 0.81), 0.43, 0.42)

    model.texture("wood").data[:] = _oak()
    model.material("oak").texrepeat[:] = (2.4, 2.4)
    model.material("slate").texrepeat[:] = (18, 6)
    model.material("deck").texrepeat[:] = (13, 13)


def perspective(model, cameras, occlusion):
    """Fixed pinhole camera aimed across the handles, 750 mm above the resting deck."""
    import mujoco as mj

    from reasoning_bench.meshes import ARM_GROUP

    camera = model.camera("top").id
    eye = np.array([0.0, -0.265, 0.750])
    target = np.array([0.0, 0.004, 0.030])
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.array([1.0, 0.0, 0.0])
    axes = np.column_stack([right, np.cross(back, right), back])
    model.cam_projection[camera] = mj.mjtProjection.mjPROJ_PERSPECTIVE
    model.cam_fovy[camera] = 32.5
    model.cam_pos[camera] = eye
    mj.mju_mat2Quat(model.cam_quat[camera], axes.ravel())
    cameras.options.geomgroup[ARM_GROUP] = 1
    model.light_diffuse[0] = [0.18, 0.165, 0.15]
    model.vis.headlight.ambient[:] = [0.26, 0.265, 0.27]
    key = np.array([0.055, 0.052, -1.0])
    model.light_dir[0] = key / np.linalg.norm(key)
    model.light_pos[0] = [-0.044, -0.0416, 0.82]
    if occlusion == "hard":
        # Move the six internal seams toward the lens by one ball radius.
        # Keep the outer boundaries fixed and the goal visible. These plates
        # carry neither inertia nor collisions.
        for i in range(7):
            plate = model.geom(f"cover_{i}")
            low = 0 if i == 0 else -0.006
            high = 0 if i == 6 else -0.006
            plate.pos[1] += (low + high) / 2
            plate.size[1] += (high - low) / 2


def matte_arms(model, scene):
    """Limit highlight clipping on the SO-101 shells in the render copy only."""
    import mujoco as mj

    from reasoning_bench.meshes import ARM_GROUP

    for geom in scene.geoms[: scene.ngeom]:
        if geom.objtype == mj.mjtObj.mjOBJ_GEOM and model.geom_group[geom.objid] == ARM_GROUP:
            geom.specular, geom.shininess = 0.13, 0.20
            geom.rgba[:3] = (0.905, 0.687, 0.207) if geom.rgba[0] > 0.7 else (0.135, 0.145, 0.16)
