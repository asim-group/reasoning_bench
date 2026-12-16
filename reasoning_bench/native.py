"""Load trusted manufacturer descriptions with MuJoCo's own URDF importer."""

import hashlib
from copy import deepcopy
from functools import cache
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .urdf import parse_urdf

# Default end frame, then home angles in the manufacturer's joint order.
MODELS = {
    "yam": ("gripper", (0, 1.875, 1.1219, -0.8177, 0, 0)),
    "wx250s": ("wx250s/ee_arm_link", (0, 0.44, 0.1, 0, 1.0307963267948965, 0)),
    "so101": ("gripper_link", (0, 0.65, 0.15, 0.77080284, 1.61946949)),
}


def path_for(name):
    if not isinstance(name, str) or name not in MODELS:
        raise ValueError("Unknown manufacturer URDF")
    return Path(__file__).with_name("assets") / name / (name + ".urdf")


@cache
def _sources():
    return {path_for(name).read_bytes(): name for name in MODELS}


def identify(path):
    """Match the full document. A filename or a few joint names are insufficient."""
    with Path(path).open("rb") as stream:
        return _sources().get(stream.read(max(map(len, _sources())) + 1))


@cache
def assets(name):
    folder = path_for(name).parent
    referenced = {Path(m.attrib["filename"]).name for m in ET.parse(path_for(name)).iter("mesh")}
    files = {f.name: f.read_bytes() for f in folder.rglob("*.stl") if f.name in referenced}
    if set(files) != referenced:
        raise ValueError(f"Missing bundled meshes for {name}")
    if name == "wx250s":
        files["interbotix_black.png"] = (folder / "meshes/interbotix_black.png").read_bytes()
    return files


@cache
def digest(name):
    sha = hashlib.sha256(path_for(name).read_bytes())
    for file, data in sorted(assets(name).items()):
        sha.update(file.encode())
        sha.update(hashlib.sha256(data).digest())
    return sha.hexdigest()


def validate_native(arm):
    name = arm["native"]
    source = path_for(name)
    if arm.get("asset_sha256") != digest(name):
        raise ValueError("The manufacturer URDF or its meshes changed")
    tip = MODELS[name][0]
    expected = parse_urdf(source, ee_link=tip, home=arm["home"])
    if any(arm[k] != expected[k] for k in expected):
        raise ValueError(f"Selected chain does not match the official {name} URDF")


@cache
def _import(name):
    # Feed only packaged URDFs to MuJoCo. Collision shapes are deliberately
    # excluded from the task contact model. Preserve every visual and fixed link.
    robot = ET.parse(path_for(name)).getroot()
    for link in robot.findall("link"):
        for collision in link.findall("collision"):
            link.remove(collision)
    for mesh in robot.iter("mesh"):
        mesh.set("filename", Path(mesh.attrib["filename"]).name)
    options = ET.SubElement(robot, "mujoco")
    ET.SubElement(options, "compiler", discardvisual="false", fusestatic="false")
    source = mj.MjSpec.from_string(ET.tostring(robot, encoding="unicode"), assets=assets(name))
    model = source.compile()
    return model, ET.fromstring(source.to_xml())


def _grasp(name, tray):
    """Fixed jaw coordinates and pad centre in the named flange frame, in SI units."""
    if name == "yam":
        q = -0.005 if tray else -0.0115
        return {"joint7": q, "joint8": q}, [0, 0, 0.136]
    if name == "wx250s":
        q = 0.015 if tray else 0.0205
        horn = np.arcsin((0.014**2 + q**2 - 0.024**2) / (2 * 0.014 * q))
        return {"left_finger": q, "right_finger": -q, "gripper": horn}, [0.050575, 0, 0]
    if tray:
        return {"gripper": -0.08}, [-0.0029, 0, -0.095]
    return {"gripper": 0.10}, [0.0036, 0, -0.096]


def _vec(values):
    return " ".join(f"{n:.15g}" for n in values)


def _lock(body, joint, q):
    """Fold a stationary finger joint into its own frame, retaining mass and mesh."""
    axis = np.fromstring(joint.get("axis", "0 0 1"), sep=" ")
    rot = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
    if joint.get("type") == "slide":
        pos = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
        offset = np.empty(3)
        mj.mju_rotVecQuat(offset, axis * q, rot)
        body.set("pos", _vec(pos + offset))
    else:
        delta, result = np.empty(4), np.empty(4)
        mj.mju_axisAngle2Quat(delta, axis, q)
        mj.mju_mulQuat(result, rot, delta)
        body.set("quat", _vec(result))
    body.remove(joint)


def chain(world, motors, spec, prefix):
    """Build the arm from the imported URDF body tree, including the actual gripper."""
    name = spec["native"]
    model, source = _import(name)
    base = deepcopy(source.find("worldbody/body"))
    world.append(base)
    tray = bool(prefix)
    jaw, grip = _grasp(name, tray)
    # Benchmark servo tuning for the shared load. In particular, YAM's
    # exported effort limit is only 1 Nm. Leave every joint limit intact.
    proximal, distal, damping = (1500, 300, 1)
    if tray and name == "so101":
        proximal, distal = 150, 50
    if tray and name == "yam":
        proximal, distal, damping = 200, 50, 2.4
    d = mj.MjData(model)
    names = [j["name"] for j in spec["joints"] if j["type"] != "fixed"]
    for key, q in zip(names, spec["home"], strict=True):
        d.joint(key).qpos[0] = q
    mj.mj_kinematics(model, d)
    for body in base.iter("body"):
        original = body.attrib["name"]
        ref = model.body(original)
        # Keep the original precision through MuJoCo's compact XML export.
        body.set("pos", _vec(ref.pos))
        body.set("quat", _vec(ref.quat))
        body.set("name", prefix + ("mount" if body is base else original))
        body.set("gravcomp", "1")
        inertial = body.find("inertial")
        if inertial is not None:
            inertial.attrib.update(
                pos=_vec(ref.ipos),
                quat=_vec(ref.iquat),
                mass=str(float(ref.mass[0])),
                diaginertia=_vec(ref.inertia),
            )
        if original == spec["ee_link"]:
            flange = body
        for joint in body.findall("joint"):
            key = joint.attrib["name"]
            if key in jaw:
                _lock(body, joint, jaw[key])
                continue
            idx = names.index(key)
            joint.set("name", prefix + key)
            joint.set("axis", _vec(model.joint(key).axis))
            joint.set("range", _vec(model.joint(key).range))
            joint.set("armature", ".002")
            ET.SubElement(
                motors,
                "position",
                joint=prefix + key,
                kp=str(proximal if idx < 3 else distal),
                dampratio=str(damping),
            )
        # Add the visuals after mount calibration to avoid a second mesh compile.
        for geom in body.findall("geom"):
            body.remove(geom)
    # The task controller references a virtual frame above the grasp centre.
    # Place the real pads at the bridge collar or handle, without stretching links.
    height = 0.070 if tray else 0.096
    offset = grip + d.body(spec["ee_link"]).xmat.reshape(3, 3).T @ [0, 0, height]
    tool = ET.SubElement(flange, "body", name=prefix + "adapter", pos=_vec(offset))
    return base, tool


def visuals(root, base, spec, prefix):
    """Copy all manufacturer visuals, including gripper branches, at their URDF origins."""
    name = spec["native"]
    _, source = _import(name)
    asset = root.find("asset")
    first = source.find("asset/mesh").attrib["name"]
    if asset.find(f"mesh[@name='{first}']") is None:
        asset.extend(deepcopy(list(source.find("asset"))))
        if name == "wx250s":
            ET.SubElement(
                asset, "texture", name="interbotix", type="2d", file="interbotix_black.png"
            )
            ET.SubElement(
                asset,
                "material",
                name="interbotix_black",
                texture="interbotix",
                specular=".27",
                shininess=".4",
            )
    bodies = {b.attrib["name"]: b for b in base.iter("body")}
    for link in source.iter("body"):
        key = link.attrib["name"]
        target = bodies[prefix + ("mount" if key == spec["base_link"] else key)]
        for geom in link.findall("geom"):
            part = deepcopy(geom)
            if name == "wx250s":
                part.set("material", "interbotix_black")
            target.append(part)
