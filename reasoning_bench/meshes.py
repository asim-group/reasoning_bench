"""Offline robot visuals shared by all tasks. Only bundled, named assets are loaded."""

from functools import cache
from pathlib import Path
from xml.etree import ElementTree as ET

from . import native
from .presets import PRESETS

ARM_GROUP = 1
SILVER = ".72 .77 .82 1"
DARK = ".095 .11 .14 1"


@cache
def _panda_files():
    directory = Path(__file__).with_name("assets") / "panda"
    return {f.name: f.read_bytes() for f in directory.glob("*.stl")}


def mesh_assets(spec):
    if spec and "native" in spec:
        return native.assets(spec["native"])
    if spec == PRESETS["panda"]:
        return _panda_files()
    return None


def _panda_mesh(asset, body, name, rgba):
    if asset.find(f"mesh[@name='{name}']") is None:
        ET.SubElement(asset, "mesh", name=name, file=name + ".stl")
    ET.SubElement(
        body,
        "geom",
        type="mesh",
        mesh=name,
        pos="0 0 0",
        rgba=rgba,
        group=str(ARM_GROUP),
        contype="0",
        conaffinity="0",
        mass="0",
    )


def arm_visuals(root, base, spec, prefix=""):
    """Match link frames to the right arm, or a named side for bimanual tasks."""
    if "native" in spec:
        return native.visuals(root, base, spec, prefix)
    if spec != PRESETS["panda"]:
        return
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for body in base.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
    _panda_mesh(asset, base, "link0", DARK)
    for i in range(len(spec["home"])):
        body = base.find(f".//body[@name='{prefix}link{i}']")
        _panda_mesh(asset, body, f"link{i + 1}", DARK if i in (0, 4, 6) else SILVER)
