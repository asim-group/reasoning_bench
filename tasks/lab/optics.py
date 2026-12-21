"""Camera lighting computed from the current MuJoCo scene and its depth buffer."""

import numpy as np
from PIL import Image, ImageFilter


def _occlusion(depth, focal):
    """Approximate short-range ambient occlusion from paired horizon angles."""
    h, w = depth.shape
    # Pixel footprint in metres at each surface, and a 32 mm search radius.
    pitch = depth / focal
    extent = 0.032
    result = np.zeros_like(depth)
    radii = (2, 6, 14)
    border = radii[-1]
    padded = np.pad(depth, border, mode="edge")
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        line = pitch * np.hypot(np.float32(dx), np.float32(dy))
        angles = []
        for sign in (-1, 1):
            horizon = np.full_like(depth, -1.0)
            for radius in radii:
                x = border + dx * sign * radius
                y = border + dy * sign * radius
                dz = depth - padded[y : y + h, x : x + w]
                distance = np.hypot(line * radius, dz)
                sine = dz / np.maximum(distance, 1e-6)
                np.maximum(horizon, sine, out=horizon, where=distance < extent)
            angles.append(horizon)
        result += np.maximum(angles[0] + angles[1] - 0.04, 0)
    return np.clip(1 - 0.065 * result, 0.65, 1)


def light_workbench(scene):
    """Configure a freshly built camera scene with a less reflective key light."""
    for light in scene.lights[: scene.nlight]:
        if light.headlight:
            light.ambient[:] *= 0.89
        elif light.castshadow:
            ray = np.array([0.39, 0.31, -1.0])
            light.dir[:] = ray / np.linalg.norm(ray)
            light.pos[:] = -ray
            light.specular[:] *= 0.52
        else:
            light.diffuse[:] *= 0.96


def capture(renderer, *, warmup_fill=False, soft_shadows=False):
    """Integrate a finite key light. No object masks or task data enter the image."""
    scene = renderer.scene
    key = next((scene.lights[i] for i in range(scene.nlight) if scene.lights[i].castshadow), None)
    if key is None:
        return renderer.render()
    original = key.dir.copy()
    # Deterministic disc samples avoid illumination flicker between observations.
    total = None
    samples = 12
    try:
        key.castshadow = False
        if warmup_fill:
            # A fresh GL context can round one fill channel differently on
            # its first draw. Prime the same frozen scene before exposure.
            renderer.render()
        fill = renderer.render().astype(np.float32)
        key.castshadow = True
        for i in range(samples):
            angle = i * 2.39996323
            radius = 0.12 * np.sqrt((i + 0.5) / samples)
            direction = original + radius * np.array([np.cos(angle), np.sin(angle), 0])
            key.dir[:] = direction / np.linalg.norm(direction)
            rgb = renderer.render().astype(np.float32)
            if total is None:
                total = rgb
            else:
                total += rgb
        key.dir[:] = original
        renderer.enable_depth_rendering()
        depth = renderer.render()
    finally:
        key.dir[:] = original
        key.castshadow = True
        renderer.disable_depth_rendering()
    camera = scene.camera[0]
    focal = depth.shape[0] * camera.frustum_near / (camera.frustum_top - camera.frustum_bottom)
    # Filter only light attenuation. Colour boundaries, contact edges, labels
    # and measured poses all stay at the original camera resolution.
    ratio = (total.sum(axis=2) / samples + 1) / (fill.sum(axis=2) + 1)
    attenuation = Image.fromarray((ratio.clip(0, 1) * 255).astype(np.uint8))
    shadow = np.asarray(attenuation.filter(ImageFilter.GaussianBlur(1.7))) / np.float32(255)
    occlusion = _occlusion(depth, focal)
    if soft_shadows:
        # Smooth the steps between the three sampled horizon radii.
        field = Image.fromarray(np.rint(occlusion * 255).astype(np.uint8))
        occlusion = np.asarray(field.filter(ImageFilter.GaussianBlur(2.35)), dtype=np.float32) / 255
    light = occlusion * shadow
    return np.rint(fill * light[:, :, None]).clip(0, 255).astype(np.uint8)
