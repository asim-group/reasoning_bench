"""Fixed-base serial arms driving the passive XY/yaw guide through a MuJoCo weld."""

import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import native
from .meshes import ARM_GROUP, arm_visuals
from .presets import PRESETS


def _vec(nums):
    return " ".join(f"{n:.8g}" for n in nums)


HEIGHT = 0.12
_DARK = ".085 .13 .18 1"
_SHELL = ".71 .78 .82 1"
_TRIM = ".08 .72 .65 1"


def _visual(body, kind, size, rgba, **attributes):
    ET.SubElement(
        body,
        "geom",
        type=kind,
        size=str(size),
        rgba=rgba,
        group=str(ARM_GROUP),
        contype="0",
        conaffinity="0",
        mass="0",
        **attributes,
    )


def _chain(world, motors, spec, prefix="", *, taku=False):
    if "native" in spec:
        return native.chain(world, motors, spec, prefix)
    base = body = ET.SubElement(world, "body", name=prefix + "mount")
    for i, j in enumerate(spec["joints"]):
        origin = _vec(j["xyz"])
        if np.linalg.norm(j["xyz"]) > 0.001:
            _visual(body, "capsule", 0.016, _SHELL, fromto="0 0 0 " + origin)
            if taku and i and np.linalg.norm(j["xyz"]) > 0.08:
                link = np.array(j["xyz"])
                for start, end, radius, color in (
                    (0.08, 0.89, 0.022, _SHELL),
                    (0.18, 0.22, 0.0225, _DARK),
                    (0.78, 0.86, 0.0225, _DARK),
                ):
                    _visual(
                        body,
                        "cylinder",
                        radius,
                        color,
                        fromto=_vec(np.r_[start * link, end * link]),
                    )
        # URDF RPY uses extrinsic X, Y, Z rotations. MuJoCo defaults to intrinsic.
        quat = np.empty(4)
        mj.mju_euler2Quat(quat, np.array(j["rpy"], dtype=float), "XYZ")
        body = ET.SubElement(
            body, "body", name=f"{prefix}link{i}", pos=origin, quat=_vec(quat), gravcomp="1"
        )
        if j["type"] == "fixed":
            continue
        slide = j["type"] == "prismatic"
        # Common synthetic link and servo parameters isolate kinematic differences.
        name = f"{prefix}axis{i}"
        ET.SubElement(body, "inertial", pos="0 0 0", mass=".022", diaginertia=".0001 .0001 .0001")
        ET.SubElement(
            body,
            "joint",
            type="slide" if slide else "hinge",
            axis=_vec(j["axis"]),
            name=name,
            range=_vec([j["lower"], j["upper"]]),
            armature=".015" if slide else ".002",
        )
        ET.SubElement(
            motors,
            "position",
            joint=name,
            kp="1500" if slide else "70",
            kv="27" if slide else "1.1",
            forcerange="-12 12" if slide else "-4 4",
        )
        axis = np.asarray(j["axis"])
        _visual(body, "cylinder", 0.022, _DARK, fromto=_vec(np.r_[-0.023 * axis, 0.023 * axis]))
        _visual(body, "cylinder", 0.014, _TRIM, fromto=_vec(np.r_[-0.024 * axis, 0.024 * axis]))
        if taku:
            _visual(body, "cylinder", 0.029, _DARK, fromto=_vec(np.r_[-0.023 * axis, 0.023 * axis]))
            _visual(body, "cylinder", 0.012, _DARK, fromto=_vec(np.r_[-0.025 * axis, 0.025 * axis]))
    tool = ET.SubElement(body, "body", name=prefix + "adapter")
    _visual(tool, "sphere", 0.019, _DARK)
    return base, tool


def _camera(world, points, square):
    # Frame the home pose and both mazes, allowing for wrist travel.
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 0.6, 0.8])
    direction = np.cross(right, up)
    points = np.vstack((points, [-0.19, -0.055, -0.012], [0.19, 0.055, 0.03]))
    x, y = points @ right, points @ up
    height = max((np.ptp(x) + 0.23) / (1 if square else 3), np.ptp(y) + 0.16)
    origin = (right * (max(x) + min(x)) + up * (max(y) + min(y))) / 2
    pos = origin + direction * (max(points @ direction) + 2 * height)
    ET.SubElement(
        world,
        "camera",
        name="arm",
        pos=_vec(pos),
        xyaxes=_vec(np.r_[right, up]),
        projection="orthographic",
        fovy=str(height),
    )


def arm_scene(source, spec):
    """Fit the calibrated arm to the handle. Only the tool can move the passive load."""
    root = ET.fromstring(source)
    world = root.find("worldbody")
    motors = root.find("actuator")
    anchor = np.array([0.0, 0.0, HEIGHT])
    motors.clear()
    base, tool = _chain(world, motors, spec, taku=spec == PRESETS["taku"])
    if spec == PRESETS["panda"]:
        # The longer Panda links need more damping to settle the single-tool
        # carriage within a press or a grid move. Keep the same torque limits.
        for motor in motors:
            motor.set("kp", "300")
            motor.set("kv", "4")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    home = mj.MjData(model)
    home.qpos[-model.nu :] = spec["home"]
    mj.mj_kinematics(model, home)
    end = home.body("adapter")
    offset = anchor - end.xpos
    base.set("pos", _vec(offset))
    tool.set("quat", _vec(end.xquat * [1, -1, -1, -1]))
    square = root.get("model") == "Blind Keys"
    points = home.xpos[model.body("mount").id :] + offset
    if "native" in spec:
        # The elbow housings extend beyond the joint origins.
        points = np.vstack((points, points + [0, 0, 0.092]))
    if spec == PRESETS["panda"]:
        points = np.vstack((points, offset - [0.105, 0, 0]))
    _camera(world, points, square)
    arm_visuals(root, base, spec)
    surface = float(world.find("geom[@type='plane']").get("pos").split()[2])
    if spec == PRESETS["g1"]:
        shoulder = home.xpos[model.body("link0").id] + offset
        _visual(world, "cylinder", 0.032, _DARK, fromto=_vec([*shoulder[:2], surface, *shoulder]))
    if spec == PRESETS["taku"]:
        _visual(world, "cylinder", 0.038, _DARK, fromto=_vec([*offset[:2], surface, *offset]))
        _visual(
            world,
            "cylinder",
            0.066,
            _DARK,
            fromto=_vec([*offset[:2], surface, *offset[:2], surface + 0.014]),
        )
    if spec == PRESETS["panda"] and offset[2] > surface:
        _visual(world, "cylinder", 0.070, _DARK, fromto=_vec([*offset[:2], surface, *offset]))
    constraint = ET.SubElement(root, "equality")
    ET.SubElement(
        constraint,
        "weld",
        name="grip",
        body1="carriage",
        body2="adapter",
        relpose=_vec(anchor) + " 1 0 0 0",
        solref=".002 1",
        solimp=".99 .999 .001",
        torquescale=".12",
        active="true",
    )
    if "native" not in spec:
        _visual(tool, "cylinder", 0.010, _DARK, fromto="0 0 0 0 0 -.086")
        _visual(tool, "cylinder", 0.014, _TRIM, fromto="0 0 -.067 0 0 -.08")
    return ET.tostring(root, encoding="unicode")


class ArmDrive:
    """Warm-started damped least squares. Only the scratch state is kinematic."""

    def __init__(self, model, spec, *, prefix="", start=0):
        self.model = model
        self.scratch = mj.MjData(model)
        self.mounts = () if prefix or spec in PRESETS.values() else (model.body("mount").id,)
        n = len(spec["home"])
        # Each serial chain consists of contiguous one-DOF joints. Free
        # bodies before it have different qpos, velocity and joint indices.
        first = model.actuator_trnid[start, 0]
        width = n + int(spec.get("passive_pitch", False))
        q0 = model.jnt_qposadr[first]
        v0 = model.jnt_dofadr[first]
        self.axes = slice(q0, q0 + width)
        self.velocities = slice(v0, v0 + width)
        self.scratch.qpos[q0 : q0 + n] = spec["home"]
        self.names = [j["name"] for j in spec["joints"] if j["type"] != "fixed"]
        self.tool = model.body(prefix + "adapter").id
        self.jac = np.empty((6, model.nv))
        self.low, self.high = model.jnt_range[first : first + width].T
        self.damping = np.eye(6) * 1e-7
        self.error = np.empty(6)
        self.quat = np.empty(4)

    def solve(self, target):
        """Return the commanded joint configuration, or None outside the workspace."""
        x, y, angle = target
        desired = np.array([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])
        return self.solve_pose((x, y, HEIGHT), desired)

    def joint_state(self, data):
        n = self.model.nu
        return {
            "joint_names": self.names.copy(),
            "qpos": data.qpos[-n:].tolist(),
            "qvel": data.qvel[-n:].tolist(),
        }

    def solve_pose(self, position, desired):
        d, m, tip = self.scratch, self.model, self.tool
        q = d.qpos[self.axes]
        for _ in range(25):
            mj.mj_kinematics(m, d)
            self.error[:3] = position - d.xpos[tip]
            mj.mju_mulQuat(self.quat, desired, d.xquat[tip] * [1, -1, -1, -1])
            mj.mju_quat2Vel(self.error[3:], self.quat, 1.0)
            if np.max(np.abs(self.error)) < 2e-6:
                # The passive adapter angle participates in IK, never in ctrl.
                return q[: len(self.names)]
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, self.jac[:3], self.jac[3:], tip)
            j = self.jac[:, self.velocities]
            step = j.T @ np.linalg.solve(j @ j.T + self.damping, self.error)
            q[:] = np.clip(q + np.clip(step, -0.12, 0.12), self.low, self.high)
        return None
