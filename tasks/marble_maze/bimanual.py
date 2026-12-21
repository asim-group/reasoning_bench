"""Two independent wrists, a passive tray and one grasp constraint per handle."""

from copy import deepcopy
from math import isclose
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from reasoning_bench.arm import ArmDrive, _chain, _vec, _visual
from reasoning_bench.meshes import arm_visuals, mesh_assets
from reasoning_bench.presets import PRESETS
from reasoning_bench.workbench import finish_wood

from .scene import HALF_SPAN, xml

SIDES = ("left", "right")
HEIGHT = 0.100
MAX_TILT = 0.14
ANCHORS = np.array([[HALF_SPAN, 0.0, HEIGHT], [-HALF_SPAN, 0.0, HEIGHT]])
SILVER = ".72 .77 .82 1"
DARK = ".095 .11 .14 1"


def _left(spec):
    """Use a second unmodified arm or reflect the chain in the sagittal plane."""
    left = deepcopy(spec)
    if spec.get("pairing") == "identical":
        return left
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
    return left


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
    parts = [
        _chain(torso, motors, arm, side + "_", taku=spec == PRESETS["taku"])
        for arm, side in zip(arms, SIDES)
    ]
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
    # Taku's shoulders share a rigid frame. Independent bases are
    # centered on their respective handles in the chosen home pose.
    origin = np.mean(offsets, axis=0)
    if spec == PRESETS["taku"]:
        origin += [0.0, -0.04, 0.12]
    torso.set("pos", _vec(origin))
    if spec != PRESETS["taku"]:
        for offset, (base, _) in zip(offsets, parts):
            # Local Y is world X. An asymmetric unreflected arm may already
            # have a lateral offset in the torso origin.
            x = offset[0] - origin[0] if spec.get("pairing") == "identical" else offset[0]
            base.set("pos", _vec([0, x, 0]))
    if "native" in spec:
        for side, (base, _) in zip(SIDES, parts):
            arm_visuals(root, base, spec, side + "_")
    elif spec == PRESETS["panda"]:
        for side, (base, _) in zip(SIDES, parts):
            arm_visuals(root, base, spec, side + "_")
            pedestal = -0.060 - origin[2]
            _visual(base, "cylinder", 0.081, DARK, fromto=_vec([0, 0, pedestal, 0, 0, 0]))
    elif spec == PRESETS["taku"]:
        # A fixed instrument column and a pair of forward-facing camera housings.
        _visual(torso, "box", ".064 .083 .107", SILVER, pos="0 0 .14")
        _visual(torso, "box", ".065 .084 .008", DARK, pos="0 0 .08")
        _visual(torso, "cylinder", 0.047, DARK, fromto="0 0 -.437 0 0 .31")
        _visual(torso, "cylinder", 0.078, DARK, fromto="0 0 -.437 0 0 -.417")
        for sign in (-1, 1):
            _visual(
                torso,
                "capsule",
                0.032,
                SILVER,
                fromto=_vec([0, sign * 0.081, 0.065, 0, sign * 0.081, 0.215]),
            )
            _visual(
                torso,
                "cylinder",
                0.051,
                DARK,
                fromto=_vec([0, sign * 0.105, 0.243, 0, sign * 0.156, 0.243]),
            )
        _visual(torso, "capsule", 0.049, SILVER, fromto=".017 -.055 .319 .017 .055 .319")
        _visual(torso, "capsule", 0.034, DARK, fromto=".042 -.058 .319 .042 .058 .319")
        for y in (-0.052, 0.052):
            _visual(
                torso, "cylinder", 0.019, SILVER, fromto=_vec([0.069, y, 0.319, 0.078, y, 0.319])
            )
            _visual(torso, "cylinder", 0.016, DARK, fromto=_vec([0.076, y, 0.319, 0.081, y, 0.319]))
    return [tool for _, tool in parts]


def _pin_mount(world):
    """Keep the URDF conversion's numeric spelling portable for gate replays.

    The packaged subtree comes from the original SO-101 fixture. Compare every
    attribute before substituting the exact reference bytes. A different
    fixture stays untouched and the strict scene and replay digests still apply.
    """
    current = world.find("body[@name='torso']")
    reference = ET.fromstring(Path(__file__).with_name("so101_mount.xml").read_bytes())
    if current is None:
        return
    a, b = list(current.iter()), list(reference.iter())
    if len(a) != len(b):
        return
    for local, recorded in zip(a, b, strict=True):
        if (local.tag, len(local), local.keys()) != (recorded.tag, len(recorded), recorded.keys()):
            return
        for key, value in recorded.items():
            if value == local.get(key):
                continue
            if key not in {"pos", "quat", "diaginertia", "axis", "fromto", "euler"}:
                return
            left, right = local.get(key).split(), value.split()
            if len(left) != len(right) or not all(
                isclose(float(x), float(y), abs_tol=1e-12, rel_tol=0)
                for x, y in zip(left, right, strict=True)
            ):
                return
    index = list(world).index(current)
    world.remove(current)
    world.insert(index, reference)


def scene(layout, spec, *, occlusion="none", build_xml=xml):
    root = ET.fromstring(build_xml(layout, occlusion=occlusion))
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
        if spec and spec.get("passive_pitch"):
            # The hinge is on the calibrated wrist, upstream of the rigid
            # gripper. MuJoCo determines its angle from the physical loads.
            ET.SubElement(
                tool,
                "inertial",
                pos="0 0 -.035",
                mass=".022",
                diaginertia=".000018 .000018 .000009",
            )
            ET.SubElement(
                tool,
                "joint",
                name=side + "_passive_pitch",
                type="hinge",
                axis="0 1 0",
                range="-.35 .35",
                damping=".002",
            )
            if "native" in spec:
                # Pivot at the round handle while the original jaw stays on the wrist.
                tool.find("joint").set("pos", "0 0 -.07")
            else:
                _visual(tool, "cylinder", 0.012, SILVER, fromto="0 -.024 0 0 .024 0")
        if not spec or "native" not in spec:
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
    if spec and "native" in spec:
        eye = np.array([0.68, -0.805, 0.69])
        look_at = np.array([0.0, 0.155, 0.163])
    if spec == PRESETS["panda"]:
        eye = np.array([0.48, -1.32, 0.91])
        look_at = np.array([0.0, 0.23, 0.28])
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
    if spec and spec.get("native") == "so101" and getattr(layout, "grooves", False):
        _pin_mount(world)
    source = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(source, assets=mesh_assets(spec))
    finish_wood(model)
    return source, model


def tray_angles(rotation):
    """Return roll and pitch in the same frame used by the policy."""
    return np.array(
        [
            np.arctan2(rotation[2, 1], rotation[1, 1]),
            np.arctan2(rotation[0, 2], rotation[0, 0]),
        ]
    )


class TwoArms:
    def __init__(self, model, spec):
        self.mounts = (
            ()
            if spec in PRESETS.values()
            else tuple(model.body(side + "_mount").id for side in SIDES)
        )
        joints = model.actuator_trnid[:, 0]
        self.positions = model.jnt_qposadr[joints]
        self.velocities = model.jnt_dofadr[joints]
        self.arms = [
            ArmDrive(model, arm, prefix=side + "_", start=i * len(spec["home"]))
            for i, (side, arm) in enumerate(zip(SIDES, (_left(spec), spec)))
        ]
        self.board = model.body("carriage").id
        self.tips = [arm.tool for arm in self.arms]
        # All six-DOF bodies are payloads (tray and loose spheres). Estimate
        # half their total weight at each handle, including the wrist fixture.
        free = model.jnt_bodyid[model.jnt_type == mj.mjtJoint.mjJNT_FREE]
        payload = model.body_mass[free].sum() / 2
        self.load = -(payload + model.body_mass[self.tips]) * model.opt.gravity[2]
        self.jac = np.empty((3, model.nv))
        self.bias = np.zeros(2)
        self.speed = np.zeros(model.nu)
        self.previous = None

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

    def loaded_command(self, data, target):
        """Track the requested tilt through arm servos while carrying the tray."""
        m = data.model
        dt = m.opt.timestep
        rotation = data.xmat[self.board].reshape(3, 3)
        # Reject small steady errors under load. Freeze the integral on
        # large tracking errors to avoid winding up during commanded turns.
        error = target[1:] - tray_angles(rotation)
        self.bias += 10 * dt * np.where(abs(error) < 0.01, error, 0)
        np.clip(self.bias, -0.008, 0.008, out=self.bias)
        desired = target.copy()
        desired[1:] = np.clip(target[1:] + self.bias, -MAX_TILT, MAX_TILT)
        command = self.command(desired)
        if command is None:
            return None

        # Convert the supporting forces to motor torques at the actual
        # handles. Only change servo setpoints, leaving the free bodies alone.
        torque = np.zeros(m.nv)
        for tip, weight in zip(self.tips, self.load):
            point = data.xpos[tip] - 0.070 * rotation[:, 2]
            mj.mj_jac(m, data, self.jac, None, point, tip)
            torque += weight * self.jac[2]
        # Compensate joint damping on the level lift. Filter the velocity
        # over 10 ms and let the original servo damping govern steering.
        velocity = 0.0
        if self.previous is not None and not np.any(target[1:]):
            velocity = (command - self.previous) / dt
        self.speed += (dt / 0.010) * (velocity - self.speed)
        self.previous = command
        effort = torque[self.velocities] - m.actuator_biasprm[:, 2] * self.speed
        return command + effort / m.actuator_gainprm[:, 0]

    def joint_state(self, data):
        return {
            "joint_names": [
                name if name.startswith(side + "_") else side + "_" + name
                for side, arm in zip(SIDES, self.arms)
                for name in arm.names
            ],
            "qpos": data.qpos[self.positions].tolist(),
            "qvel": data.qvel[self.velocities].tolist(),
        }
