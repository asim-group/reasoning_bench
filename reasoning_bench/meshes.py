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
def _files(robot):
    directory = Path(__file__).with_name("assets") / robot
    return {f.name: f.read_bytes() for f in directory.iterdir() if f.suffix.lower() == ".stl"}


def mesh_assets(spec):
    if spec and "native" in spec:
        return native.assets(spec["native"])
    for name in ("g1", "panda"):
        if spec == PRESETS[name]:
            return _files(name)
    return None


def mesh(asset, body, name, rgba, pos="0 0 0"):
    ext = ".stl" if name.startswith("link") else ".STL"
    if asset.find(f"mesh[@name='{name}']") is None:
        ET.SubElement(asset, "mesh", name=name, file=name + ext)
    ET.SubElement(
        body,
        "geom",
        type="mesh",
        mesh=name,
        pos=pos,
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
    if spec not in (PRESETS["panda"], PRESETS["g1"]):
        return
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for body in base.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
    panda = spec == PRESETS["panda"]
    if panda:
        mesh(asset, base, "link0", DARK)
    for i, joint in enumerate(spec["joints"][:-1]):
        if panda:
            name = f"link{i + 1}"
            dark = i in (0, 4, 6)
        else:
            name = joint["name"].replace("right_", prefix or "right_").replace("_joint", "_link")
            dark = i in (2, 4, 6)
        mesh(asset, base.find(f".//body[@name='{prefix}link{i}']"), name, DARK if dark else SILVER)
