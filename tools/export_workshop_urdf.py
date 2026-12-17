"""Export the standalone two-pan workshop balance with centred, captive test masses.

The workshop MJCF supplies all geometry and inertial properties. The URDF is a
passive mechanism. The same three joints move freely without external contact.
"""

import argparse
from math import atan2, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "tasks/balance/assets/workshop.xml"
DRAWINGS = "https://lehrerfortbildung-bw.de/u_berufsbezogen/profil/technik/fb1/11_projekt_balkenwaage/material/"


def _numbers(values):
    return " ".join(f"{n:.15g}" if abs(n) > 1e-14 else "0" for n in values)


def _mesh(asset, directory):
    """Write the closed surface in original body coordinates scaled to metres."""
    xyz = np.fromstring(asset.get("vertex"), sep=" ").reshape(-1, 3)
    xyz *= np.fromstring(asset.get("scale"), sep=" ")
    faces = np.fromstring(asset.get("face"), sep=" ", dtype=int).reshape(-1, 3)
    xyz = xyz[faces]
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    records = np.zeros(len(faces), dtype=[("normal", "<3f4"), ("xyz", "<9f4"), ("attr", "<u2")])
    records["normal"] = normals
    records["xyz"] = xyz.reshape(-1, 9)
    with (directory / (asset.get("name") + ".stl")).open("wb") as stream:
        stream.write(b"Reasoning Bench workshop balance, reconstructed from ZSL drawings".ljust(80))
        stream.write(len(faces).to_bytes(4, "little"))
        stream.write(records.tobytes())


def _inertial(link, body):
    """Rotate principal moments into the URDF link axes at the mass centre."""
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, body.iquat)
    rotation = rotation.reshape(3, 3)
    tensor = (rotation * body.inertia) @ rotation.T
    attrs = {
        f"i{'xyz'[i]}{'xyz'[j]}": _numbers((tensor[i, j],)) for i in range(3) for j in range(i, 3)
    }
    node = ET.SubElement(link, "inertial")
    ET.SubElement(node, "origin", xyz=_numbers(body.ipos))
    ET.SubElement(node, "mass", value=_numbers(body.mass))
    ET.SubElement(node, "inertia", **attrs)


def _visual(link, geom):
    def part(shape, xyz, rpy="0 0 0", **attributes):
        visual = ET.SubElement(link, "visual")
        ET.SubElement(visual, "origin", xyz=xyz, rpy=rpy)
        ET.SubElement(ET.SubElement(visual, "geometry"), shape, **attributes)
        ET.SubElement(visual, "material", name=geom.get("material"))

    kind = geom.get("type")
    pos = geom.get("pos", "0 0 0")
    size = np.fromstring(geom.get("size", ""), sep=" ")
    if kind == "mesh":
        part("mesh", pos, filename=geom.get("mesh") + ".stl")
    elif kind == "box":
        part("box", pos, size=_numbers(2 * size))
    elif kind == "cylinder":
        # The two pin cylinders have a single roll about X.
        rpy = geom.get("euler", "0 0 0")
        part("cylinder", pos, rpy, radius=str(size[0]), length=str(2 * size[1]))
    elif kind == "capsule":
        # URDF has no capsule primitive. Two round ends cap each support wire.
        start, end = np.fromstring(geom.get("fromto"), sep=" ").reshape(2, 3)
        x, y, z = end - start
        rpy = _numbers((0, atan2(np.hypot(x, y), z), atan2(y, x)))
        length = str(np.linalg.norm(end - start))
        part("cylinder", _numbers((start + end) / 2), rpy, length=length, radius=str(size[0]))
        for point in (start, end):
            part("sphere", _numbers(point), radius=str(size[0]))
    else:
        raise ValueError(f"Unknown workshop geometry {kind}")


def _joint(robot, source, parent, child):
    limits = source.get("range")
    joint = ET.SubElement(
        robot, "joint", name=source.get("name"), type="revolute" if limits else "continuous"
    )
    ET.SubElement(joint, "origin", xyz=child.get("pos"))
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child.get("name"))
    ET.SubElement(joint, "axis", xyz=source.get("axis"))
    ET.SubElement(joint, "dynamics", damping=source.get("damping"))
    if limits:
        lo, hi = limits.split()
        # A URDF revolute joint also requires effort and velocity metadata.
        # This hinge is unpowered. The velocity field is a nominal ceiling.
        ET.SubElement(joint, "limit", lower=lo, upper=hi, effort="0", velocity="10")


def export(out, left_g=50, right_g=50):
    """Write a portable, fixed-base URDF and three local STL files."""
    if any(not isfinite(mass) or mass < 0 for mass in (left_g, right_g)):
        raise ValueError("Added masses must be finite and nonnegative")
    source = ET.parse(SOURCE)
    for side, grams in (("left", left_g), ("right", right_g)):
        load = source.find(f".//geom[@name='load_{side}']")
        load.set("mass", str(grams / 1000))
    model = mj.MjModel.from_xml_string(ET.tostring(source.getroot(), encoding="unicode"))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    robot = ET.Element("robot", name="workshop_balance")
    robot.append(
        ET.Comment(
            f" Reasoning Bench reconstruction from {DRAWINGS} "
            "See tasks/balance/assets/README.md for dimensions, estimates and limitations. "
            f"Centred loads (left, right) in grams: {left_g:g}, {right_g:g}. "
            "Loads contribute to pan inertia. No actuators or collision geometry. "
            "Exported from workshop.xml by tools/export_workshop_urdf.py. "
        )
    )
    settings = ET.SubElement(robot, "mujoco")
    ET.SubElement(settings, "compiler", discardvisual="false", fusestatic="false")
    ET.SubElement(settings, "option", **source.find("option").attrib)
    for mesh in source.findall("asset/mesh"):
        _mesh(mesh, out.parent)
    for mat in source.findall("asset/material"):
        material = ET.SubElement(robot, "material", name=mat.get("name"))
        ET.SubElement(material, "color", rgba=mat.get("rgba"))
    for body in source.findall(".//body"):
        name = body.get("name")
        link = ET.SubElement(robot, "link", name=name)
        _inertial(link, model.body(name))
        for geom in body.findall("geom"):
            if float(geom.get("mass", "1")) > 0:
                _visual(link, geom)
        joint = body.find("joint")
        if joint is not None:
            parent = "standard" if name == "yoke" else "yoke"
            _joint(robot, joint, parent, body)
    ET.indent(robot)
    ET.ElementTree(robot).write(out, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=SOURCE.with_suffix(".urdf"))
    cli.add_argument("--left-g", type=float, default=50)
    cli.add_argument("--right-g", type=float, default=50)
    args = cli.parse_args()
    try:
        export(args.out, args.left_g, args.right_g)
    except ValueError as exc:
        cli.error(str(exc))
