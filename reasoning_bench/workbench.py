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

    def top_scene(self, data):
        """Prepare the overhead renderer without sampling an exposure yet."""
        if self.top is None:
            self.top = mj.Renderer(data.model, height=self.height, width=self.width)
        self.top.update_scene(data, camera="top", scene_option=self.options)
        return self.top

    def observation(self, data):
        return self.top_scene(data).render()

    def overview(self, data, drive):
        if self.replay is None:
            self.replay = mj.Renderer(data.model, height=self.height, width=self.width)
        if drive is None:
            self.replay.update_scene(data, camera="detail")
        else:
            self.replay.update_scene(data, camera="arm")
            prepare_overview(self.replay.scene, data, drive)
        return self.replay.render()

    def close(self):
        for renderer in (self.top, self.replay):
            if renderer is not None:
                renderer.close()
        self.top = self.replay = None


def add_decor(scene):
    """Finish the current MuJoCo decoration slot and include it in depth passes."""
    # mjv_initGeom does not initialize object IDs or transparency sort state.
    # Negative segmentation IDs exclude visible surfaces from the depth buffer.
    geom = scene.geoms[scene.ngeom]
    geom.objtype = mj.mjtObj.mjOBJ_UNKNOWN
    geom.objid = -1
    geom.category = mj.mjtCatBit.mjCAT_DECOR
    geom.segid = scene.ngeom
    geom.camdist = 0
    geom.transparent = 0
    scene.ngeom += 1


def _pedestals(scene, data, mounts):
    """Draw the calibrated fixed bases in the spectator view only."""
    m = data.model
    table = np.flatnonzero(m.geom_matid == m.material("oak").id)[0]
    surface = data.geom_xpos[table, 2]
    if m.geom_type[table] == mj.mjtGeom.mjGEOM_BOX:
        surface += m.geom_size[table, 2]
    kind = mj.mjtGeom.mjGEOM_CYLINDER
    dark, silver = [0.085, 0.13, 0.18, 1], [0.57, 0.62, 0.67, 1]
    for mount in mounts:
        x, y, z = data.xpos[mount]
        if z < surface - 1e-4:
            continue
        top = max(z, surface + 0.012)
        for radius, low, high, color in (
            (0.046, surface, surface + 0.009, dark),
            (0.031, surface + 0.009, top, silver),
            (0.034, top, top + 0.008, dark),
        ):
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                geom,
                kind,
                np.zeros(3),
                np.zeros(3),
                np.eye(3).ravel(),
                np.array(color, dtype=np.float32),
            )
            mj.mjv_connector(geom, kind, radius, np.array([x, y, low]), np.array([x, y, high]))
            add_decor(scene)


def prepare_overview(scene, data, drive):
    """Style the live and replay views. The policy sees the original top view."""
    if drive.mounts:
        _pedestals(scene, data, drive.mounts)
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
