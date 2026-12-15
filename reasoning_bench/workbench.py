"""Shared workbench finishes. Textures are independent of episode layouts."""

from functools import cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .meshes import ARM_GROUP


def worktop(source):
    """Apply the same oak surface to an existing non-contact studio floor."""
    root = ET.fromstring(source)
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="wood",
        type="2d",
        builtin="flat",
        width="512",
        height="512",
        rgb1=".62 .46 .32",
    )
    ET.SubElement(
        asset,
        "material",
        name="oak",
        texture="wood",
        texuniform="true",
        texrepeat="1.6 1.6",
        specular=".13",
        shininess=".28",
    )
    floor = root.find("worldbody/geom[@type='plane']")
    floor.attrib.pop("rgba", None)
    floor.set("material", "oak")
    floor.set("size", "0 0 .01")
    return ET.tostring(root, encoding="unicode")


def finish_wood(model):
    """Upload grain into this model's texture buffer before a renderer is created."""
    start = model.tex_adr[model.texture("wood").id]
    pixels = _grain()
    model.tex_data[start : start + pixels.size] = pixels


@cache
def _grain():
    """Deterministic longitudinal grain, independent of episode seeds."""
    y, x = np.mgrid[:512, :512] * (2 * np.pi / 512)
    bend = y + 0.006 * np.sin(2 * x + 3 * y) + 0.008 * np.cos(x - 4 * y)
    rng = np.random.default_rng(42)
    fibers = rng.normal(0, 4, (512, 1)) + rng.normal(0, 1.8, x.shape)
    shade = fibers + 3 * np.sin(109 * bend) + 6 * np.cos(17 * bend) + 4 * np.sin(9 * bend)
    return (np.array([158, 126, 97]) + shade[:, :, None]).astype("uint8").ravel()


class Cameras:
    """Lazy, independent GL contexts for policy observations and replay shots.

    Switching cameras on a single context can leave the previous shadow map
    active on the next draw. Headless runs create neither renderer.
    """

    def __init__(self, width=640, height=640):
        self.width, self.height = width, height
        self.options = mj.MjvOption()
        self.options.geomgroup[ARM_GROUP] = 0
        self.top = None
        self.replay = None

    def observation(self, data):
        if self.top is None:
            self.top = mj.Renderer(data.model, height=self.height, width=self.width)
        self.top.update_scene(data, camera="top", scene_option=self.options)
        return self.top.render()

    def overview(self, data, drive):
        if self.replay is None:
            self.replay = mj.Renderer(data.model, height=self.height, width=self.width)
        if drive is None:
            self.replay.update_scene(data, camera="detail")
        else:
            _arm_camera(self.replay, data)
        return self.replay.render()

    def close(self):
        for renderer in (self.top, self.replay):
            if renderer is not None:
                renderer.close()
        self.top = self.replay = None


def _arm_camera(renderer, data):
    """Widen the fixture lights for replay. The policy sees the original top view."""
    renderer.update_scene(data, camera="arm")
    scene = renderer.scene
    for light in scene.lights[: scene.nlight]:
        if light.headlight:
            light.ambient[:] = (0.32, 0.33, 0.35)
            light.diffuse[:] = (0.16, 0.16, 0.16)
        else:
            # Move the studio spots back to cover the full arm above the table.
            if not light.castshadow or light.cutoff > 0:
                light.pos[:] *= 3.5
                light.exponent = 2
                light.cutoff = 72
            light.diffuse[:] *= 0.82
