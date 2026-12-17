"""Offline robot visuals shared by all tasks. Only bundled, named assets are loaded."""

from functools import cache
from pathlib import Path
from xml.etree import ElementTree as ET

from . import native
from .presets import PANDA, PRESETS

ARM_GROUP = 1
SILVER = ".72 .77 .82 1"
DARK = ".095 .11 .14 1"


@cache
def _panda_files():
    return {f.name: f.read_bytes() for f in PANDA.parent.glob("*.stl")}


def mesh_assets(spec):
    if spec and "native" in spec:
        return native.assets(spec["native"])
    if spec == PRESETS["panda"]:
        return _panda_files()
    return None


@cache
def _description():
    return ET.parse(PANDA)


# Use a slightly darker albedo in the lit scene to preserve highlights on the
# white shell. The material groups themselves follow the original COLLADA.
_FINISH = {
    "shell": (".85 .87 .89 1", ".34", ".52"),
    "alloy": (SILVER, ".63", ".65"),
    "flange": (SILVER, ".63", ".65"),
    "slate": (DARK, ".18", ".25"),
    "graphite": (DARK, ".18", ".25"),
}


def panda_visuals(asset, body, link_name):
    """Attach all material groups at the visual origins from the bundled URDF."""
    link = _description().find(f"link[@name='{link_name}']")
    for visual in link.findall("visual"):
        file = visual.find("geometry/mesh").get("filename")
        name = Path(file).stem
        if asset.find(f"mesh[@name='{name}']") is None:
            ET.SubElement(asset, "mesh", name=name, file=file)
        color = visual.find("material")
        finish = color.get("name")
        material = f"panda_{finish}"
        if asset.find(f"material[@name='{material}']") is None:
            rgba, specular, shininess = _FINISH.get(
                finish, (color.find("color").get("rgba"), ".24", ".35")
            )
            ET.SubElement(
                asset, "material", name=material, rgba=rgba, specular=specular, shininess=shininess
            )
        # The only non-identity visual transform is the right finger's half turn.
        origin = visual.find("origin")
        pose = {} if origin is None else {"pos": origin.get("xyz"), "euler": origin.get("rpy")}
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=name,
            material=material,
            group=str(ARM_GROUP),
            contype="0",
            conaffinity="0",
            mass="0",
            **pose,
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
    panda_visuals(asset, base, "panda_link0")
    for i in range(len(spec["home"])):
        body = base.find(f".//body[@name='{prefix}link{i}']")
        panda_visuals(asset, body, f"panda_link{i + 1}")
