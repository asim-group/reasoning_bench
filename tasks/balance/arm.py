"""Torque-limited joint tracking and two independently driven, frictional fingertips."""

import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from reasoning_bench.arm import ArmDrive, _chain, _vec, _visual
from reasoning_bench.meshes import DARK, SILVER, arm_visuals
from reasoning_bench.presets import PANDA, PRESETS

TOOL = 0.1034
BASE = (0.09, 0.50, 0.010)
YAW = -math.pi / 2
DOWN = np.array([0.0, math.cos(YAW / 2), math.sin(YAW / 2), 0.0])


def _dynamics(root, body, link):
    """Use the identified mass, centroid and full tensor from the bundled URDF."""
    for mesh in link.findall("collision/geometry/mesh"):
        filename = mesh.get("filename")
        name = filename.removesuffix(".stl")
        ET.SubElement(root.find("asset"), "mesh", name=name, file=filename)
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=name,
            contype="16",
            conaffinity="3",
            rgba="0 0 0 0",
            group="3",
        )
    old = body.find("inertial")
    if old is not None:
        body.remove(old)
    inertia = link.find("inertial/inertia")
    ET.SubElement(
        body,
        "inertial",
        pos=link.find("inertial/origin").get("xyz"),
        mass=link.find("inertial/mass").get("value"),
        fullinertia=" ".join(inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")),
    )


def _gripper(root, hand, robot):
    motors = root.find("actuator")
    fingers = {}
    if robot is not None:
        _dynamics(root, hand, robot.find("link[@name='panda_hand']"))
    else:
        ET.SubElement(
            hand, "inertial", pos="-.01 0 .03", mass=".73", diaginertia=".001 .0025 .0017"
        )
        _visual(hand, "box", ".028 .049 .024", SILVER, pos="0 0 .032")
        _visual(hand, "cylinder", ".033 .006", DARK, pos="0 0 .006")
    for sign, side in ((1, "left"), (-1, "right")):
        name = f"jaw_{side}"
        body = fingers[sign] = ET.SubElement(hand, "body", name=name, pos="0 0 .0584")
        if robot is not None:
            link = robot.find(f"link[@name='panda_{side}finger']")
            _dynamics(root, body, link)
            for box in link.findall("collision"):
                origin = box.find("origin")
                half = np.fromstring(box.find("geometry/box").get("size"), sep=" ") / 2
                pad = ET.SubElement(
                    body,
                    "geom",
                    type="box",
                    size=_vec(half),
                    pos=origin.get("xyz"),
                    euler=origin.get("rpy"),
                    rgba="0 0 0 0",
                    contype="16",
                    conaffinity="3",
                    group="3",
                )
                # The last box in each upstream finger is its rubber tip.
        else:
            ET.SubElement(
                body,
                "inertial",
                pos="0 0 0",
                mass=".015",
                diaginertia=".000002375 .000002375 .00000075",
            )
            _visual(body, "box", ".009 .005 .022", SILVER, pos=f"0 {sign * 0.011} .022")
            pad = ET.SubElement(
                body,
                "geom",
                type="box",
                size=".00875 .0076 .00925",
                pos=f"0 {sign * 0.00758} .04525",
                rgba=".055 .062 .068 1",
                contype="16",
                conaffinity="3",
                group="1",
            )
        ET.SubElement(
            body,
            "joint",
            type="slide",
            name=name,
            axis=f"0 {sign} 0",
            range="0 .04",
            damping=".3",
            armature=".08",
        )
        ET.SubElement(
            motors,
            "position",
            joint=name,
            name=name,
            kp="4000",
            kv="72",
            forcerange="-16 16",
            ctrlrange="0 .04",
        )
        pad.attrib.update(
            name=f"pad_{side}",
            priority="1",
            friction="1.1 .002 .00001",
            condim="4",
            solref=".004 1",
            solimp=".95 .98 .0003",
        )
    if robot is not None:
        from .hand_mesh import visuals

        visuals(root, hand, fingers)


def validate_balance_arm(spec):
    """Reject known incompatible arms before building the full scene."""
    if "native" in spec or spec == PRESETS["taku"] or len(spec["home"]) < 6:
        raise ValueError(
            "Balance requires --robot panda, --robot carriage or a compatible 6+ joint "
            "arm with a downward-facing flange and Panda workspace."
        )


def _arm(root, spec):
    world = root.find("worldbody")
    motors = root.find("actuator")
    if spec is None:
        # The Cartesian fixture also needs a tilting wrist to follow the deck.
        stage = ET.SubElement(world, "body", name="stage")
        for i, axis in enumerate(np.eye(3)):
            name = f"rail{i}"
            ET.SubElement(stage, "joint", type="slide", name=name, axis=_vec(axis))
            ET.SubElement(motors, "position", joint=name, kp="12000", kv="190", forcerange="-60 60")
        ET.SubElement(stage, "inertial", pos="0 0 0", mass=".05", diaginertia=".001 .001 .001")
        wrist = ET.SubElement(stage, "body", name="wrist")
        ET.SubElement(wrist, "joint", type="hinge", name="pitch", axis="0 1 0", armature=".02")
        ET.SubElement(motors, "position", joint="pitch", kp="450", kv="6", forcerange="-8 8")
        hand = ET.SubElement(wrist, "body", name="hand", quat=_vec(DOWN))
        _gripper(root, hand, None)
        return
    validate_balance_arm(spec)
    start = len(motors)
    base, tool = _chain(world, motors, spec)
    base.set("pos", _vec(BASE))
    base.set("euler", _vec((0, 0, YAW)))
    arm_visuals(root, base, spec)
    _visual(base, "cylinder", ".088 .005", DARK, pos="0 0 -.005")
    _visual(base, "cylinder", ".089 .001", SILVER, pos="0 0 -.006")
    robot = ET.parse(PANDA) if spec == PRESETS["panda"] else None
    for i, motor in enumerate(motors[start:]):
        name = motor.get("joint")
        joint = base.find(f".//joint[@name='{name}']")
        body = base.find(f".//body[@name='link{name[4:]}']")
        body.set("gravcomp", "0")
        # Servo gains are benchmark settings. The Panda's torque limits
        # and inertia tensors come from its description.
        if robot is not None:
            _dynamics(root, body, robot.find(f"link[@name='panda_link{i + 1}']"))
            effort = robot.find(f"joint[@name='panda_joint{i + 1}']/limit").get("effort")
            kp = (4500, 6000, 4300, 4500, 2000, 1800, 1200)[i]
            kv = (200, 265, 185, 158, 51, 60, 30)[i]
        else:
            effort, kp, kv = "60", 3000, 80
        joint.set("armature", ".08" if i < 4 else ".025")
        motor.attrib.update(kp=str(kp), kv=str(kv), forcerange=f"-{effort} {effort}")
    _gripper(root, ET.SubElement(tool, "body", name="hand"), robot)


def add_arm(root, spec):
    """Add the hand, optional URDF chain and spectator camera before compilation."""
    world = root.find("worldbody")
    _arm(root, spec)
    eye = np.array([0.80, -1.60, 0.98])
    target = np.array([0.035, 0.12, 0.335])
    view = eye - target
    view /= np.linalg.norm(view)
    right = np.cross((0, 0, 1), view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    ET.SubElement(world, "camera", name="arm", pos=_vec(eye), xyaxes=_vec((*right, *up)), fovy="30")


class BalanceArm:
    """Track a smooth reference. Only the IK scratch state is kinematic."""

    mounts = ()
    down = DOWN

    def __init__(self, model, spec):
        self.model = model
        # The robot drives are appended after any equipment actuators.
        width = len(spec["home"]) if spec is not None else 4
        self.controls = slice(model.nu - 2 - width, model.nu - 2)
        self.ik = None
        if spec is not None:
            self.ik = ArmDrive(model, spec, start=self.controls.start)
            self.axes, self.velocities = self.ik.axes, self.ik.velocities
        else:
            self.axes = slice(model.nq - 6, model.nq - 2)
            self.velocities = slice(model.nv - 6, model.nv - 2)
        self.kp = model.actuator_gainprm[self.controls, 0]
        self.kv = -model.actuator_biasprm[self.controls, 2]
        self.hand = model.body("hand").id
        self.pads = {model.geom(f"pad_{side}").id for side in ("left", "right")}

    def joint_state(self, data):
        return {
            "joint_names": self.ik.names.copy(),
            "qpos": np.round(data.qpos[self.axes], 6).tolist(),
            "qvel": np.round(data.qvel[self.velocities], 6).tolist(),
        }

    def target_pose(self, position, pitch):
        """Flange pose for a grasp with the finger pads parallel to the cube faces."""
        x, y, z = position
        flange = x + TOOL * math.sin(pitch), y, z + TOOL * math.cos(pitch)
        tilt = np.array([math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0])
        desired = np.empty(4)
        mj.mju_mulQuat(desired, tilt, self.down)
        return flange, desired

    def solve(self, position, pitch=0.0):
        flange, desired = self.target_pose(position, pitch)
        if self.ik is None:
            return np.array([*flange, pitch])
        q = self.ik.solve_pose(flange, desired)
        if q is None:
            raise RuntimeError("The arm cannot reach this balance grasp. Try --robot panda.")
        return q.copy()

    def initialize(self, d, position, opening):
        self.target = self.solve(position)
        d.qpos[self.axes] = self.target
        d.qpos[-2:] = d.ctrl[-2:] = opening / 2
        mj.mj_forward(self.model, d)

    def drive(self, data):
        # Feed forward the arm's gravity and Coriolis terms. External load
        # enters through the contact solver and causes real tracking error.
        data.ctrl[self.controls] = self.target + data.qfrc_bias[self.velocities] / self.kp

    def tip(self, data):
        return data.xpos[self.hand] + TOOL * data.xmat[self.hand].reshape(3, 3)[:, 2]
