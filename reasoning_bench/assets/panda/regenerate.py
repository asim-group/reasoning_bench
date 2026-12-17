"""Rebuild local Franka geometry and URDF from an unmodified franka_ros checkout."""

import argparse
import shutil
import subprocess
import tempfile
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

COMMIT = "ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98"
COLORS = {
    "1 1 1 1": "shell",
    "0.9019608 0.9215686 0.9294118 1": "alloy",
    "0.8980392 0.9176471 0.9294118 1": "flange",
    "0.2509804 0.2509804 0.2509804 1": "graphite",
    "0.25 0.25 0.25 1": "slate",
    "0.03921569 0.5411765 0.7803922 1": "blue",
    "1 0 0 1": "red",
    "0 1 0 1": "green",
}


def _expand(source):
    import xacro

    with tempfile.TemporaryDirectory() as tmp:
        # Resolve the package without a ROS installation. The files on disk in
        # the source checkout remain unchanged.
        root = Path(tmp) / "robots"
        shutil.copytree(source / "robots", root)
        for f in root.rglob("*.xacro"):
            f.write_text(f.read_text().replace("$(find franka_description)", tmp))
        doc = xacro.process_file(
            str(root / "panda" / "panda.urdf.xacro"),
            mappings={"gazebo": "true", "hand": "true", "parent": ""},
        )
        return ET.fromstring(doc.toxml())


def _triangles(path):
    """Read the specific Z-up, metre-scale, triangle-only COLLADA files in franka_ros."""
    root = ET.parse(path).getroot()
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    by_id = {n.get("id"): n for n in root.findall(".//*[@id]")}
    assert root.findtext("asset/up_axis") == "Z_UP"
    assert float(root.find("asset/unit").get("meter")) == 1
    groups = defaultdict(list)
    for node in root.findall(".//visual_scene/node"):
        transform = np.fromstring(node.findtext("matrix"), sep=" ").reshape(4, 4)
        geom = by_id[node.find("instance_geometry").get("url")[1:]]
        for faces in geom.findall("mesh/triangles"):
            material = by_id[faces.get("material")]
            effect = by_id[material.find("instance_effect").get("url")[1:]]
            color = effect.findtext(".//diffuse/color")
            vertex = faces.find("input[@semantic='VERTEX']")
            vertices = by_id[vertex.get("source")[1:]]
            pos = by_id[vertices.find("input[@semantic='POSITION']").get("source")[1:]]
            xyz = np.fromstring(pos.findtext("float_array"), sep=" ").reshape(-1, 3)
            world = xyz @ transform[:3, :3].T + transform[:3, 3]
            indices = np.fromstring(faces.findtext("p"), sep=" ", dtype=int)
            stride = 1 + max(int(i.get("offset")) for i in faces.findall("input"))
            triangles = indices[int(vertex.get("offset")) :: stride].reshape(-1, 3)
            assert len(triangles) == int(faces.get("count"))
            groups[color].append(world[triangles])
    return {color: np.concatenate(parts) for color, parts in groups.items()}


def _stl(path, triangles):
    # Keep every original triangle, including seams between materials.
    facets = np.zeros(len(triangles), dtype=[("normal", "<3f4"), ("xyz", "<9f4"), ("attr", "<u2")])
    a, b, c = np.moveaxis(triangles, 1, 0)
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    facets["normal"] = normals / np.maximum(lengths, 1e-20)
    facets["xyz"] = triangles.reshape(-1, 9)
    with path.open("wb") as stream:
        stream.write(
            b"Reasoning Bench: converted Franka Robotics franka_ros DAE, Apache-2.0".ljust(80)
        )
        stream.write(len(facets).to_bytes(4, "little"))
        stream.write(facets.tobytes())


def generate(source, out):
    out.mkdir(parents=True, exist_ok=True)
    robot = _expand(source)
    for element in list(robot):
        if element.tag in ("gazebo", "transmission"):
            robot.remove(element)
    robot.insert(
        0,
        ET.Comment(
            f" Franka Robotics franka_ros {COMMIT}, Apache-2.0. "
            "Reasoning Bench expanded Xacro with hand and inertia, removed Gazebo extensions "
            "and converted visual meshes to local STL by material. See README.md. "
        ),
    )
    settings = ET.SubElement(robot, "mujoco")
    ET.SubElement(settings, "compiler", discardvisual="false", fusestatic="false")
    for link in robot.findall("link"):
        for mesh in link.findall("./collision/geometry/mesh"):
            name = Path(mesh.get("filename")).name
            dest = out / f"collision_{name}"
            shutil.copyfile(source / "meshes" / "collision" / name, dest)
            mesh.set("filename", dest.name)
        for visual in link.findall("visual"):
            filename = visual.find("geometry/mesh").get("filename")
            path = source / "meshes" / "visual" / Path(filename).name
            for color, triangles in _triangles(path).items():
                name = COLORS[color]
                dest = out / (f"{path.stem}.stl" if name == "shell" else f"{path.stem}_{name}.stl")
                _stl(dest, triangles)
                part = deepcopy(visual)
                part.find("geometry/mesh").set("filename", dest.name)
                material = ET.SubElement(part, "material", name=name)
                ET.SubElement(material, "color", rgba=color)
                link.insert(list(link).index(visual), part)
            link.remove(visual)
    ET.indent(robot)
    ET.ElementTree(robot).write(out / "panda.urdf", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    git = ["git", "-C", str(args.checkout)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != COMMIT:
        parser.error(f"Check out franka_ros {COMMIT}")
    if subprocess.check_output(git + ["status", "--porcelain", "--", "franka_description"]):
        parser.error("Use a clean franka_description checkout")
    generate(args.checkout / "franka_description", args.out)
