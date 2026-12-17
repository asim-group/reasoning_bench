"""Kinematic top-down grasp fixture for the balance.

The hand is a mocap body. The task controller latches a cube to it only during
transport. A matching IK solution drives the arm visuals without transmitting
actuator loads to the scale or exposing cube masses through wrist torque.
"""

import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from reasoning_bench.arm import ArmDrive, _chain, _vec, _visual
from reasoning_bench.meshes import DARK, SILVER, arm_visuals
from reasoning_bench.presets import PRESETS

# Distance from the hand mount to the centre of a grasped block.
TOOL = 0.104
BASE = (0.09, 0.50, 0.010)
YAW = -math.pi / 2
TEAL = ".055 .63 .58 1"
PAD = ".032 .039 .05 1"


def _gripper(world):
    hand = ET.SubElement(world, "body", name="hand", mocap="true", pos="0 -.15 .36")
    _visual(hand, "cylinder", ".033 .006", DARK, pos="0 0 .098")
    _visual(hand, "cylinder", ".034 .002", TEAL, pos="0 0 .092")
    _visual(hand, "box", ".048 .028 .015", SILVER, pos="0 0 .075")
    _visual(hand, "box", ".049 .026 .004", DARK, pos="0 0 .056")
    _visual(hand, "box", ".046 .013 .003", PAD, pos="0 0 .049")
    for sign in (-1, 1):
        for part, size, rgba, dx, z in (
            ("slide", ".007 .012 .006", DARK, 0.005, 0.044),
            ("finger", ".004 .010 .027", SILVER, 0.006, 0.012),
            ("pad", ".001 .010 .015", PAD, 0.001, 0),
        ):
            _visual(
                hand,
                "box",
                size,
                rgba,
                name=f"jaw_{sign}_{part}",
                pos=_vec((sign * (0.025 + dx), 0, z)),
            )
        _visual(
            hand,
            "cylinder",
            ".003 .001",
            DARK,
            pos=_vec((sign * 0.035, -0.028, 0.076)),
            euler="1.57079633 0 0",
        )


def validate_balance_arm(spec):
    """Reject known incompatible arms before building the full scene."""
    if "native" in spec or spec == PRESETS["taku"] or len(spec["home"]) < 6:
        raise ValueError(
            "Balance requires --robot panda, --robot carriage or a compatible 6+ joint "
            "arm with a downward-facing flange and Panda workspace."
        )


def add_arm(root, spec):
    """Add the hand, optional URDF chain and spectator camera before compilation."""
    world = root.find("worldbody")
    _gripper(world)
    if spec is not None:
        validate_balance_arm(spec)
        base, _ = _chain(world, root.find("actuator"), spec)
        base.set("pos", _vec(BASE))
        base.set("euler", _vec((0, 0, YAW)))
        arm_visuals(root, base, spec)
        _visual(base, "cylinder", ".088 .005", DARK, pos="0 0 -.005")
        _visual(base, "cylinder", ".089 .001", SILVER, pos="0 0 -.006")
    eye = np.array([0.80, -1.60, 0.98])
    target = np.array([0.035, 0.12, 0.335])
    view = eye - target
    view /= np.linalg.norm(view)
    right = np.cross((0, 0, 1), view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    ET.SubElement(world, "camera", name="arm", pos=_vec(eye), xyaxes=_vec((*right, *up)), fovy="30")


class BalanceArm:
    """Track the gripper pose with a separate, warm-started IK scratch state."""

    mounts = ()

    def __init__(self, model, spec):
        self.hand = model.body("hand").mocapid[0]
        self.jaws = []
        for sign in (-1, 1):
            for part in ("slide", "finger", "pad"):
                local = model.geom(f"jaw_{sign}_{part}").pos
                self.jaws.append((local, float(local[0]), sign))
        self.ik = None
        self.last = None
        if spec is not None:
            n = len(spec["home"])
            self.controls = slice(model.nu - n, model.nu)
            self.ik = ArmDrive(model, spec, start=self.controls.start)
            self.home = np.asarray(spec["home"])
            # Rz(-pi/2) Rx(pi) maps the Panda flange to a downward approach.
            self.down = np.array([0.0, math.cos(YAW / 2), math.sin(YAW / 2), 0.0])

    def joint_state(self, data):
        ik = self.ik
        return {
            "joint_names": ik.names.copy(),
            "qpos": data.qpos[ik.axes].tolist(),
            "qvel": data.qvel[ik.velocities].tolist(),
        }

    def update(self, data, position, pitch, opening):
        """Set the hand centre in metres, Y rotation in radians and jaw gap in metres."""
        q = data.mocap_quat[self.hand]
        data.mocap_pos[self.hand] = position
        q[:] = math.cos(pitch / 2), 0, math.sin(pitch / 2), 0
        for local, origin, sign in self.jaws:
            local[0] = origin + sign * (opening - 0.05) / 2
        if self.ik is None:
            return
        pose = (*position, pitch)
        if pose == self.last:
            return
        x, y, z = position
        flange = x + TOOL * math.sin(pitch), y, z + TOOL * math.cos(pitch)
        desired = np.empty(4)
        mj.mju_mulQuat(desired, q, self.down)
        target = self.ik.solve_pose(flange, desired)
        if target is None:
            self.ik.scratch.qpos[self.ik.axes] = self.home
            target = self.ik.solve_pose(flange, desired)
        if target is None:
            raise RuntimeError("The arm cannot reach this balance grasp. Try --robot panda.")
        data.qpos[self.ik.axes] = data.ctrl[self.controls] = target
        data.qvel[self.ik.velocities] = 0
        self.last = pose
