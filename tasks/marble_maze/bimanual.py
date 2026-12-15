"""Two independent wrists, a passive tray and one grasp constraint per handle."""

from copy import deepcopy
from functools import cache
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from linked_mazes.arm import ARM_GROUP, ArmDrive, _chain, _visual
from linked_mazes.presets import PRESETS
from linked_mazes.scene import _vec

from .scene import HALF_SPAN, xml

SIDES = ("left", "right")
HEIGHT = 0.100
ANCHORS = np.array([[HALF_SPAN, 0.0, HEIGHT], [-HALF_SPAN, 0.0, HEIGHT]])
SILVER = ".72 .77 .82 1"
DARK = ".095 .11 .14 1"


def _left(spec):
    """Reflect the right chain in the sagittal plane, preserving URDF axis signs."""
    left = deepcopy(spec)
    if spec == PRESETS["panda"]:
        # Two standard Panda arms on separate bases. Both use the native axes.
        for j in left["joints"]:
            j["name"] = "left_" + j["name"].removeprefix("right_")
        return left
    index = 0
    for j in left["joints"]:
        j["name"] = j["name"].replace("right_", "left_")
        j["xyz"][1] *= -1
        j["rpy"][0] *= -1
        j["rpy"][2] *= -1
        if j["type"] == "fixed":
            continue
        axis = np.array(j["axis"]) * [1.0, -1.0, 1.0]
        if j["type"] != "prismatic":
            axis *= -1
        if np.dot(axis, j["axis"]) < 0:
            axis *= -1
            j["lower"], j["upper"] = -j["upper"], -j["lower"]
            left["home"][index] *= -1
        j["axis"] = axis.tolist()
        index += 1
    if spec == PRESETS["g1"]:
        left["joints"][0]["xyz"][1] = 0.10022
    return left


@cache
def _assets():
    return {f.name: f.read_bytes() for f in Path(__file__).with_name("g1").glob("*.STL")}


def _mesh(asset, body, name, rgba=SILVER, pos="0 0 0"):
    ET.SubElement(asset, "mesh", name=name, file=name + ".STL")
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


def _gripper(tool):
    _visual(tool, "cylinder", 0.017, DARK, fromto="0 0 0 0 0 -.023")
    _visual(tool, "cylinder", 0.0175, ".06 .62 .59 1", fromto="0 0 -.014 0 0 -.018")
    _visual(tool, "box", ".023 .018 .012", SILVER, pos="0 0 -.034")
    _visual(tool, "box", ".024 .019 .004", DARK, pos="0 0 -.045")
    for sign in (-1, 1):
        _visual(tool, "box", ".004 .015 .017", DARK, pos=f"{sign * 0.010} 0 -.063")
        _visual(tool, "box", ".001 .013 .009", ".18 .22 .24 1", pos=f"{sign * 0.0055} 0 -.071")


def _stage(world, motors, side, anchor):
    body = ET.SubElement(world, "body", name=side + "_stage", gravcomp="1")
    ET.SubElement(body, "inertial", pos="0 0 0", mass=".025", diaginertia=".00015 .00015 .00015")
    for i, axis in enumerate(("0 0 1", "1 0 0", "0 1 0")):
        name = f"{side}{i}"
        ET.SubElement(body, "joint", name=name, type="hinge" if i else "slide", axis=axis)
        ET.SubElement(
            motors, "position", joint=name, kp="6" if i else "1600", kv=".13" if i else "25"
        )
    return ET.SubElement(body, "body", name=side + "_adapter", pos=_vec(anchor))


def _arms(root, spec):
    world = root.find("worldbody")
    motors = root.find("actuator")
    torso = ET.SubElement(world, "body", name="torso", euler="0 0 -1.57079632679")
    arms = [_left(spec), spec]
    parts = [_chain(torso, motors, arm, side + "_") for arm, side in zip(arms, SIDES)]
    for actuator in motors:
        if actuator.get("kp") == "70":
            actuator.set("kp", "200")
            actuator.set("kv", "2")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    d.qpos[-m.nu :] = arms[0]["home"] + arms[1]["home"]
    mj.mj_kinematics(m, d)
    offsets = []
    for side, anchor, (base, tool) in zip(SIDES, ANCHORS, parts):
        tip = d.body(side + "_adapter")
        tool.set("quat", _vec(tip.xquat * [1, -1, -1, -1]))
        offsets.append(anchor - tip.xpos)
    # Both shoulders belong to the same rigid torso. Custom chains mount as a
    # mirrored pair of manipulators, centered individually at their home poses.
    origin = np.mean(offsets, axis=0)
    if spec == PRESETS["taku"]:
        origin += [0.0, -0.04, 0.12]
    if spec == PRESETS["g1"]:
        origin += [0.0, 0.04, 0.04]
    torso.set("pos", _vec(origin))
    if spec not in (PRESETS["g1"], PRESETS["taku"]):
        for offset, (base, _) in zip(offsets, parts):
            base.set("pos", _vec([0, offset[0], 0]))
    if spec == PRESETS["g1"]:
        asset = root.find("asset")
        _mesh(asset, torso, "torso_link_rev_1_0")
        _mesh(asset, torso, "head_link", DARK, ".0039635 0 -.044")
        for side, (base, tool) in zip(SIDES, parts):
            for body in base.iter("body"):
                for geom in body.findall("geom"):
                    body.remove(geom)
            for i, joint in enumerate(spec["joints"][:-1]):
                name = joint["name"].replace("right_", side + "_").replace("_joint", "_link")
                _mesh(
                    asset,
                    base.find(f".//body[@name='{side}_link{i}']"),
                    name,
                    DARK if i in (2, 4, 6) else SILVER,
                )
        _visual(torso, "cylinder", 0.073, DARK, fromto="0 0 -.14 0 0 .035")
    elif spec == PRESETS["taku"]:
        _visual(torso, "box", ".077 .112 .118", SILVER, pos="0 0 .123")
        _visual(torso, "box", ".06 .09 .044", DARK, pos=".033 0 .32")
        _visual(torso, "cylinder", 0.043, DARK, fromto="0 0 -.33 0 0 .31")
    return [tool for _, tool in parts]


def scene(layout, spec):
    root = ET.fromstring(xml(layout))
    world = root.find("worldbody")
    tools = (
        _arms(root, spec)
        if spec
        else [
            _stage(world, root.find("actuator"), side, anchor)
            for side, anchor in zip(SIDES, ANCHORS)
        ]
    )
    eq = ET.SubElement(root, "equality")
    for side, anchor, tool in zip(SIDES, ANCHORS, tools):
        _gripper(tool)
        ET.SubElement(
            eq,
            "weld",
            name=side + "_grip",
            body1="carriage",
            body2=side + "_adapter",
            relpose=_vec(anchor) + " 1 0 0 0",
            active="false",
            solref=".002 1",
            solimp=".99 .999 .001",
            torquescale=".10",
        )
    ET.SubElement(
        eq, "weld", name="stand", body1="carriage", solref=".002 1", solimp=".99 .999 .001"
    )
    look_at = np.array([0.0, 0.14, 0.3 if spec == PRESETS["taku"] else 0.222])
    eye = np.array([0.32, -0.975, 0.818])
    view = eye - look_at
    right = np.cross([0, 0, 1], view)
    right /= np.linalg.norm(right)
    up = np.cross(view / np.linalg.norm(view), right)
    ET.SubElement(
        world,
        "camera",
        name="arm",
        pos=_vec(eye),
        xyaxes=_vec(np.r_[right, up]),
        fovy="46" if spec == PRESETS["taku"] else "35",
    )
    source = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(source, assets=_assets() if spec == PRESETS["g1"] else None)
    model.tex_data[:] = _grain()
    return source, model


@cache
def _grain():
    """Deterministic longitudinal grain, independent of episode seeds."""
    y, x = np.mgrid[:512, :512] * (2 * np.pi / 512)
    bend = y + 0.006 * np.sin(2 * x + 3 * y) + 0.008 * np.cos(x - 4 * y)
    rng = np.random.default_rng(42)
    fibers = rng.normal(0, 4, (512, 1)) + rng.normal(0, 1.8, x.shape)
    shade = fibers + 3 * np.sin(109 * bend) + 6 * np.cos(17 * bend) + 4 * np.sin(9 * bend)
    return (np.array([158, 126, 97]) + shade[:, :, None]).astype("uint8").ravel()


class TwoArms:
    def __init__(self, model, spec):
        self.arms = [
            ArmDrive(model, arm, prefix=side + "_", start=i * len(spec["home"]))
            for i, (side, arm) in enumerate(zip(SIDES, (_left(spec), spec)))
        ]

    def command(self, target):
        z, roll, pitch = target
        quat = np.empty(4)
        mj.mju_euler2Quat(quat, np.array([roll, pitch, 0.0]), "xyz")
        wrist = np.empty(3)
        commands = []
        for arm, anchor in zip(self.arms, ANCHORS):
            mj.mju_rotVecQuat(wrist, anchor, quat)
            wrist[2] += z
            q = arm.solve_pose(wrist, quat)
            if q is None:
                return None
            commands.append(q)
        return np.concatenate(commands)

    def joint_state(self, data):
        n = data.model.nu
        return {
            "joint_names": [name for arm in self.arms for name in arm.names],
            "qpos": data.qpos[-n:].tolist(),
            "qvel": data.qvel[-n:].tolist(),
        }
