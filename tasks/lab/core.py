"""Shared tabletop, servo loop and measured evidence for the manipulation lab."""

import hashlib
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from balance.arm import BalanceArm, add_arm

from reasoning_bench.meshes import mesh_assets
from reasoning_bench.presets import PRESETS
from reasoning_bench.workbench import add_decor, finish_wood, worktop

PANDA = PRESETS["panda"]
START = np.array([-100.0, 150.0, 200.0, 60.0])
RATES = np.array([2.175] * 4 + [2.61] * 3 + [0.2] * 2)
RATED = "panda-rated-v1"
COLORS = {
    "slate": ".11 .16 .21",
    "steel": ".65 .7 .74",
    "brass": ".93 .64 .26",
    "teal": ".025 .57 .52",
    "amber": ".98 .56 .085",
    "ivory": ".92 .89 .79",
    "red": ".81 .16 .09",
    "rubber": ".09 .095 .105",
    "blue": ".13 .38 .71",
}


@dataclass
class Design:
    prompt: str
    world: str
    skills: dict[str, list[tuple]]
    reference: list[str]
    observe: Callable
    grade: Callable
    budget: int
    assets: str = ""
    # Keep the 100 Hz trajectory clock and integrate brief impacts more finely.
    substeps: int = 1
    # Optional joint interpolation paths for fixtures with narrow clearances.
    joint_skills: dict[str, list[tuple]] | None = None
    # Private calibration commands for reachability tests only.
    reference_skills: dict[str, list[tuple]] | None = None
    # Build fresh contact history for each trial, even when reusing one design.
    contact_rule: Callable[[mj.MjModel], Callable[[mj.MjData], bool]] | None = None
    template_hint: str = ""
    precision_load_cell: bool = False
    cameras: dict[str, dict[str, str]] | None = None
    remember_inspection: bool = False
    warmup_fill: bool = False
    tendons: str = ""
    exposure_times: tuple[float, ...] = ()
    # Optional world yaw in radians for each waypoint of a private Panda path.
    reference_yaw: dict[str, tuple[float, ...]] | None = None
    # Internal parts retain their collision geometry but do not enter policy images.
    concealed_bodies: tuple[str, ...] = ()
    sensor_profile: str | None = None
    # Older trials used independently driven fingers. Keep their scenes replayable.
    coupled_jaws: bool = False
    # Evaluate task-specific terminal events on every integration step.
    failure: Callable[[mj.MjData], str] | None = None
    # Shorter feedback intervals for tasks with freely swinging loads.
    settle_ms: int = 300
    # Optional shorter transport window from first hand contact.
    contact_deadline_ms: int | None = None
    # Passive mechanical linkages between moving parts of the fixture.
    equalities: str = ""
    fitted_pads: bool = False
    pad_friction: float | None = None
    rate_limited: bool = False
    # A complete equipment model can supply its own assets, worktop and actuators.
    fixture_xml: str | None = None
    start_pose: tuple[float, float, float, float] | None = None
    # Require the full hold at the end of the observation window after landing.
    terminal_hold: bool = False
    palm_profile: str | None = None
    soft_shadows: bool = False


def _couple_jaws(root):
    """Approximate the Panda URDF's finger mimic with a compliant constraint."""
    # The joint axes already point in opposite directions, so travel is 1:1.
    # Use the same response as workbench contacts for the linkage and stops.
    ref, imp = ".004 1", ".99 .999 .0004"
    ET.SubElement(
        ET.SubElement(root, "equality"),
        "joint",
        name="finger_mimic",
        joint1="jaw_right",
        joint2="jaw_left",
        polycoef="0 1 0 0 0",
        solref=ref,
        solimp=imp,
    )
    for side in ("left", "right"):
        joint = root.find(f".//joint[@name='jaw_{side}']")
        joint.attrib.update(solreflimit=ref, solimplimit=imp)


def scene(design):
    root = ET.fromstring(
        design.fixture_xml
        if design.fixture_xml is not None
        else worktop(f"""
    <mujoco model="Panda workbench">
      <compiler angle="radian" autolimits="true"/>
      <option timestep=".002" gravity="0 0 -9.81" cone="elliptic" impratio="10"
              integrator="implicitfast" tolerance="1e-10">
        <flag diagexact="enable"/>
      </option>
      <visual>
        <global offwidth="1280" offheight="1280"/>
        <quality offsamples="4" shadowsize="2048"/>
        <map znear=".0025" shadowclip=".34" shadowscale=".7"/>
        <headlight diffuse=".14 .15 .15" ambient=".43 .43 .44" specular=".14 .14 .14"/>
      </visual>
      <default>
        <geom friction=".5 .001 .00001" condim="4" solref=".004 1" solimp=".99 .999 .0004"/>
      </default>
      <asset>{design.assets}</asset>
      <worldbody>
        <light type="directional" pos="-.42 -.61 1.15" dir=".51 .37 -1"
               diffuse=".25 .23 .21" specular=".78 .76 .69"/>
        <light type="directional" pos=".52 -.26 .87" dir="-.75 .31 -1"
               diffuse=".15 .17 .19" specular=".67 .75 .83" castshadow="false"/>
        <light type="directional" pos=".18 .5 .83" dir=".62 -.95 -1"
               diffuse=".19 .20 .21" specular=".60 .64 .68" castshadow="false"/>
        <camera name="top" pos="0 -.29 .82" xyaxes="1 0 0 0 .943 .333" fovy="32"/>
        <camera name="side" pos=".69 -.23 .265" xyaxes=".316 .949 0 -.28 .094 .955" fovy="38"/>
        <camera name="detail" pos=".36 -.66 .52" xyaxes=".878 .479 0 -.27 .49 .83" fovy="35"/>
        <geom name="table" type="plane" size="0 0 .01" contype="1" conaffinity="2"/>
        {design.world}
      </worldbody>
      <actuator/>
    </mujoco>""")
    )
    if design.tendons:
        root.append(ET.fromstring(f"<tendon>{design.tendons}</tendon>"))
    for name, settings in (design.cameras or {}).items():
        root.find(f"worldbody/camera[@name='{name}']").attrib.update(settings)
    for name in design.concealed_bodies:
        for geom in root.find(f"worldbody/body[@name='{name}']").iter("geom"):
            geom.set("group", "5")
    palette = COLORS if design.fixture_xml is None else {}
    for name, color in palette.items():
        metal = name in ("steel", "brass")
        ET.SubElement(
            root.find("asset"),
            "material",
            name=name,
            rgba=color + " 1",
            specular=".82" if metal else ".24",
            shininess=".48" if metal else ".22",
        )
    add_arm(root, PANDA)
    if design.palm_profile is not None:
        from . import palm

        if design.palm_profile != palm.PROFILE:
            raise ValueError("Invalid palm profile for this fixture")
        palm.apply(root)
    if design.pad_friction is not None:
        if not np.isfinite(design.pad_friction) or design.pad_friction <= 0 or design.fitted_pads:
            raise ValueError("Expected positive sliding friction on the standard Panda pads")
        for side in ("left", "right"):
            pad = root.find(f".//geom[@name='pad_{side}']")
            _, torsion, rolling = pad.get("friction").split()
            pad.set("friction", f"{design.pad_friction} {torsion} {rolling}")
    if design.fitted_pads:
        from .rail_pad import fit_rail_pads

        fit_rail_pads(root)
    if design.coupled_jaws:
        _couple_jaws(root)
    if design.equalities:
        group = root.find("equality")
        if group is None:
            group = ET.SubElement(root, "equality")
        group.extend(ET.fromstring(f"<constraints>{design.equalities}</constraints>"))
    return ET.tostring(root, encoding="unicode")


def frame_workbench(renderer, data, camera):
    """Draw the bench surround outside the workspace without adding collision bodies."""
    renderer.update_scene(data, camera=camera)
    front = (
        camera == "detail"
        and mj.mj_name2id(data.model, mj.mjtObj.mjOBJ_MATERIAL, "socket_pin") >= 0
    )
    if isinstance(camera, str) and camera not in ("side", "end") and not front:
        return
    view = renderer.scene

    # The low profile and macro lenses can see beyond the top of the table.
    # Mount the painted panels and aluminium trim on the render scene only.
    def panel(axis, side, distance, span, z, thickness, height, color, offset=0.0):
        if view.ngeom >= view.maxgeom:
            return
        size = np.array([span / 2, span / 2, height / 2])
        size[axis] = thickness / 2
        pos = np.array([offset, offset, z])
        pos[axis] = side * distance
        geom = view.geoms[view.ngeom]
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_BOX,
            size,
            pos,
            np.eye(3).ravel(),
            np.array([*color, 1], dtype=np.float32),
        )
        geom.specular = 0.06
        add_decor(view)

    for axis in (0, 1):
        for side in (-1, 1):
            panel(axis, side, 1.235, 2.48, 0.42, 0.016, 0.86, (0.74, 0.75, 0.74))
            panel(axis, side, 1.214, 2.44, 0.023, 0.026, 0.046, (0.22, 0.25, 0.27))
            panel(axis, side, 1.213, 2.44, 0.047, 0.029, 0.004, (0.62, 0.66, 0.68))
            for offset in (-0.9, -0.3, 0.3, 0.9):
                panel(axis, side, 1.226, 0.003, 0.45, 0.003, 0.8, (0.49, 0.50, 0.49), offset)


class Trial:
    def __init__(self, design, *, dt=0.002, on_frame=None):
        self.design = design
        source = scene(design)
        self.scene_hash = hashlib.sha256(source.encode()).hexdigest()
        self.model = m = mj.MjModel.from_xml_string(source, assets=mesh_assets(PANDA))
        finish_wood(m)
        if dt not in (0.001, 0.002):
            raise ValueError("Use a 1 or 2 ms integration step")
        # 32 and 64 are reserved for offline convergence checks of brief impacts.
        if type(design.substeps) is not int or design.substeps not in (1, 2, 4, 8, 16, 32, 64):
            raise ValueError("Use a power of two from 1 through 64 for physics substeps")
        m.opt.timestep = self.dt = dt / design.substeps
        self.data = d = mj.MjData(m)
        self.arm = self.drive = BalanceArm(m, PANDA)
        self._viewer = None
        self.optics = {}
        self.pose = (
            START.copy() if design.start_pose is None else np.array(design.start_pose, float)
        )
        if design.sensor_profile == "scale-transfer-v1":
            from balance import scene as balance

            balance.finish_materials(m)
            d.joint("pivot").qpos[0] = -balance.LIMIT
        self.arm.initialize(d, self.pose[:3] / 1000, self.pose[3] / 1000)
        self.on_frame = on_frame
        self.on_step = None
        self.ticks = self.contacts = self.stall = self.used = 0
        self.peak_speed = self.penetration = self.peak_force = 0.0
        self.error = ""
        self.finished = False
        self.external = False
        self.force = 0.0
        self.normal_impulse = 0.0
        self.budget = design.budget
        self._force = np.zeros(6)
        self.pads = None
        self.pad_monitor = None
        self._is_arm = m.geom_contype == 16
        self._contact_rule = design.contact_rule(m) if design.contact_rule else None
        self._contacts_valid = self._contact_rule is None
        self._settle(0.2)
        self.initial = self.observe()

    def video_frame(self):
        if self._viewer is None:
            self._viewer = mj.Renderer(self.model, height=640, width=640)
        images = []
        for camera in ("arm", "detail"):
            frame_workbench(self._viewer, self.data, camera)
            images.append(self._viewer.render())
        return np.hstack(images)

    def close(self):
        self.on_frame = None
        for camera in self.optics.values():
            camera.close()
        self.optics.clear()
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def observe(self):
        return self.design.observe(self.data)

    def success(self):
        return bool(
            not self.error
            and self._contacts_valid
            and self.force < 0.05
            and self.design.grade(self.data)
        )

    def _step(self):
        m, d = self.model, self.data
        self.external |= bool(d.qfrc_applied.any() or d.xfrc_applied.any())
        self.arm.drive(d)
        mj.mj_step(m, d)
        self.ticks += 1
        self.peak_speed = max(self.peak_speed, np.max(np.abs(d.qvel[-9:]) / RATES))
        self.force = 0.0
        if self.pads is not None:
            self.pads.begin_step()
        if d.ncon:
            if self._contact_rule is not None:
                self._contacts_valid = self._contact_rule(d)
            self.penetration = max(self.penetration, -d.contact.dist.min())
            pairs = d.contact.geom
            ids = np.flatnonzero(self._is_arm[pairs[:, 0]] | self._is_arm[pairs[:, 1]])
            force = 0.0
            for i in ids:
                mj.mj_contactForce(m, d, i, self._force)
                force += self._force[0]
                if self.pads is not None:
                    self.pads.contact(d.contact[i], self._force)
            self.force = force
            self.normal_impulse += force * self.dt
            self.contacts += int(force > 0.1)
            self.peak_force = max(self.peak_force, force)
            self.stall = self.stall + 1 if force > 75 else 0
            if force > 120 or self.stall * self.dt >= 0.008:
                self.error = "overload"
        else:
            self.stall = 0
        if d.warning.number.any() or self.penetration > 0.006:
            self.error = "invalid_physics"
        if not self.error and self.design.failure is not None:
            self.error = self.design.failure(d)
        # A contact impulse can drive a stationary finger beyond its speed
        # rating even when the target path itself stays within bounds.
        if self.design.rate_limited and self.peak_speed > 1:
            self.error = self.error or "speed_limit"
        if self.pad_monitor is not None:
            self.pad_monitor.peak = max(self.pad_monitor.peak, self.force)
        if self.on_step is not None:
            self.on_step(self)
        if self.on_frame and self.ticks % round(0.04 / self.dt) == 0:
            self.on_frame(self)

    def _settle(self, seconds):
        for _ in range(round(seconds / self.dt)):
            if self.error or self.finished:
                break
            self._step()

    def _stroke(self, waypoint, *, joint=False):
        target = np.asarray(waypoint, dtype=float)
        if not np.all(np.isfinite(target)) or not 0 < target[-1] <= 10000:
            raise ValueError("Invalid motor target")
        dest, ms = target[:-1], target[-1]
        if joint:
            last = np.r_[self.arm.target, self.pose[3]]
            if (
                len(dest) != 8
                or np.any(dest[:7] < self.arm.ik.low)
                or np.any(dest[:7] > self.arm.ik.high)
            ):
                raise ValueError("Joint target outside Panda limits")
        else:
            last = self.pose.copy()
        if not 0 <= dest[-1] <= 80:
            raise ValueError("Jaw aperture outside 0–80 mm")
        n = max(1, round(ms / 10), int(np.ceil(abs(dest[-1] - last[-1]) * 0.52)))
        q = self.arm.target.copy()
        path = [np.r_[q, last[-1] / 2000]]
        for u in np.linspace(0, 1, n + 1)[1:]:
            p = last + (dest - last) * (u**3 * (10 + u * (-15 + 6 * u)))
            pos = p[:7] if joint else self.arm.solve(p[:3] / 1000)
            path.append(np.r_[pos, p[-1] / 2000])
        path = np.array(path)
        # The largest displacement is for one of n intervals. Stretch the
        # entire path by that interval's ratio, retaining 10% servo headroom.
        # Earlier recordings used the single interval count as a total.
        segment_s = np.max(abs(np.diff(path, axis=0)) / RATES[:8])
        intervals = n if self.design.rate_limited else 1
        steps = max(n, int(np.ceil(intervals * segment_s / 0.009)))
        if self.pad_monitor is not None:
            steps = max(steps, self.pad_monitor.descent_steps(self, path))
        if steps > n:
            ns = np.linspace(0, n, steps + 1)
            path = np.array([np.interp(ns, np.arange(n + 1), col) for col in path.T]).T
        for start, end in itertools.pairwise(path):
            v = (end - start) * 100
            offset = self.arm.kv / self.arm.kp * v[:7]
            for i in range(round(0.01 / self.dt)):
                self.arm.target = start[:7] + i * self.dt * v[:7] + offset
                self.data.ctrl[-2:] = start[7] + (i + 1) * self.dt * v[7]
                self._step()
                if self.finished:
                    # The deadline may fall inside a long joint command.
                    self.pose = np.r_[
                        self.arm.tip(self.data) * 1000, 1000 * self.data.qpos[-2:].sum()
                    ]
                    return
                if self.error:
                    return
                if self.pad_monitor is not None and self.pad_monitor.stop(self):
                    # The drive holds its measured angles. Settling, contact
                    # loads and the normal overload checks continue in act().
                    self.arm.target = self.data.qpos[self.arm.axes].copy()
                    self.pose = np.r_[self.arm.tip(self.data) * 1000, 2000 * self.data.ctrl[-1]]
                    return
        self.arm.target = path[-1, :7].copy()
        if joint:
            self.arm.ik.scratch.qpos[self.arm.axes] = self.arm.target
            self.pose = np.r_[self.arm.tip(self.data) * 1000, dest[-1]]
        else:
            self.pose = dest.copy()

    def act(self, name):
        if self.error or self.finished or self.used >= self.budget:
            raise ValueError("Episode already ended")
        if isinstance(name, str):
            if name not in self.design.skills:
                raise ValueError("Unknown skill")
            path = self.design.skills[name]
            joint = False
        elif (
            isinstance(name, list) and len(name) == 9 and all(type(x) in (float, int) for x in name)
        ):
            path = [name]
            joint = True
        else:
            raise ValueError("Use a skill or seven joint targets, aperture and duration")
        self.used += 1
        if self.pad_monitor is not None:
            self.pad_monitor.begin(self)
        if self.pads is not None:
            self.pads.begin_command()
        for waypoint in path:
            self._stroke(waypoint, joint=joint)
            if self.error or self.finished:
                break
        self._settle(self.design.settle_ms / 1000)
        if self.pads is not None:
            self.pads.finish_command()
        return self.observe()
