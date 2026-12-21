"""One arm makes reversible measurements and a single irreversible placement."""

import hashlib
from collections import deque
from math import atan2, cos, degrees, sin
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from reasoning_bench.meshes import mesh_assets
from reasoning_bench.workbench import Cameras, finish_wood

from . import scene
from .arm import BalanceArm, add_arm
from .layout import ANGLE_DEG, HOLD_MS, MARKS, valid_action

# Coordinates are the centre of the payload, not the wrist.
PARK = np.array((-0.08, -0.02, 0.375))
OPEN = 0.070
CLOSED = 0.044  # each spring closes an extra 3 mm to establish ~12 N of normal force
CLEAR = 0.335
RELEASE_GAP = 0.079
OPEN_MS = 170


def _normal(pitch):
    return np.array([sin(pitch), 0.0, cos(pitch)])


def release_position(mm, pitch=-scene.LIMIT):
    """Markings are distances along the deck. Approach along its surface normal."""
    along = np.array([cos(pitch), 0.0, -sin(pitch)])
    return scene.PIVOT + along * (mm / 1000) + _normal(pitch) * (scene.MAT_TOP + scene.HALF)


def _build(layout, arm, palm_profile=None):
    root = ET.fromstring(scene.xml(layout))
    add_arm(root, arm)
    if palm_profile is not None:
        from lab import palm

        from reasoning_bench.presets import PRESETS

        if palm_profile != palm.PROFILE or arm != PRESETS["panda"]:
            raise ValueError("Invalid Panda palm profile")
        palm.apply(root)
    source = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(source, assets=mesh_assets(arm))
    finish_wood(model)
    scene.finish_materials(model)
    return model, hashlib.sha256(source.encode()).hexdigest()


class BalanceTrial:
    def __init__(
        self, layout, *, arm=None, on_frame=None, camera=None, renderer=None, palm_profile=None
    ):
        if camera not in (None, "scale") or renderer not in (None, "cycles", "cycles-lens"):
            raise ValueError("Unsupported Balance camera")
        self.camera, self.renderer = camera, renderer
        self.cycles = None
        self.layout = layout
        self.model, self.scene_hash = _build(layout, arm, palm_profile)
        self.data = d = mj.MjData(self.model)
        self.hand = BalanceArm(self.model, arm)
        self.drive = self.hand if arm else None
        self.position = PARK.copy()
        self.pitch = 0.0
        self.opening = OPEN
        self.hand.initialize(d, self.position, self.opening)
        self.pivot = d.joint("pivot")
        self.motor = d.actuator("reference_motor")
        self.cubes = [d.body(f"cube{i}") for i in range(3)]
        self.mat = self.model.geom("mat").id
        self.cube_ids = [self.model.geom(f"cube{i}").id for i in range(3)]
        self.on_frame = on_frame
        self.cameras = Cameras(lighting="scale")
        self.reason = ""
        self.loaded = None
        self.station = None
        self.probes = self.dwell = self.ticks = 0
        self.trace = []
        self.peak = 0.0
        self.peak_mat = self.peak_mat_20ms = 0.0
        self.mat_window = deque(maxlen=round(0.020 / self.model.opt.timestep))
        self.stop_window = deque(maxlen=round(0.040 / self.model.opt.timestep))
        self._force = np.zeros(6)
        self.axis = self.model.joint("pivot").dofadr[0]
        self.stops = {
            i: int(self.model.geom(i).name.startswith("stop_right"))
            for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith(("stop_left", "stop_right"))
        }
        # The reference alone holds the left end against its stop. Initialise
        # at the stop and let MuJoCo resolve pad compression under gravity.
        self.pivot.qpos[0] = -scene.LIMIT
        self.contact_tick = None
        self.withdrawal = None
        mj.mj_forward(self.model, d)

    @property
    def done(self):
        return bool(self.reason)

    @property
    def angle(self):
        return degrees(self.pivot.qpos[0])

    @property
    def displayed_angle(self):
        """mj_step updates qpos one step ahead of the geometry in the viewer."""
        rot = self.data.geom("needle").xmat.reshape(3, 3)
        return degrees(atan2(rot[0, 2], rot[2, 2]))

    def image(self):
        if self.renderer:
            if self.cycles is None:
                from .optics import BalanceCamera

                self.cycles = BalanceCamera(self)
            return self.cycles.image()
        return self.cameras.observation(self.data)

    def video_frame(self):
        return np.hstack(
            (
                self.cameras.overview(self.data, self.drive),
                self.cameras.observation(self.data),
            )
        )

    def close(self):
        self.withdrawal = None
        if self.cycles is not None:
            self.cycles.close()
        self.cameras.close()

    def proprio(self):
        return np.round([*self.hand.tip(self.data), self.data.qpos[-2:].sum()], 6).tolist()

    def readings(self):
        return {
            **self.layout.public(),
            "probes_left": max(0, self.layout.probe_limit - self.probes),
            "needle_deg": list(self.trace),
        }

    def _tick(self):
        d = self.data
        self.hand.drive(d)
        mj.mj_step(self.model, d)
        self.ticks += 1
        self._mat_load()
        if self.on_frame:
            self.stop_window.append(self.stop_forces())
            if self.ticks % 20 == 0:
                self.on_frame(self)

    def _move(self, destination, ms, gap=OPEN, pitch=0.0):
        for _ in self._stroke(destination, ms, gap, pitch):
            self._tick()

    def _stroke(self, destination, ms, gap=OPEN, pitch=0.0):
        """Set the actuator targets for one physics step at each iteration."""
        # Minimum-jerk Cartesian stroke. Solve IK at 100 Hz and interpolate
        # joint references at 500 Hz. Each step integrates the actuators.
        start, opening, tilt = self.position, self.opening, self.pitch
        delta = np.asarray(destination) - start
        ticks = ms // 10
        hand = self.hand
        prev = hand.target
        for i in range(1, ticks + 1):
            u = i / ticks
            s = u**3 * (10 + u * (-15 + 6 * u))
            self.position = start + delta * s
            self.pitch = tilt + s * (pitch - tilt)
            next_q = hand.solve(self.position, self.pitch)
            velocity = (next_q - prev) / 0.010
            feedforward = (hand.kv / hand.kp) * velocity
            new_gap = opening + (gap - opening) * s
            for sample in range(5):
                hand.target = prev + (0.002 * sample) * velocity + feedforward
                self.data.ctrl[-2:] = (
                    self.opening + (new_gap - self.opening) * (sample + 1) / 5
                ) / 2
                yield
            self.opening, prev = new_gap, next_q
        hand.target = prev

    def _gripped(self, cube):
        target = self.cube_ids[cube]
        pads = set()
        for contact in self.data.contact:
            a, b = contact.geom
            if a == target or b == target:
                pads.add(b if a == target else a)
        return self.hand.pads <= pads

    def pad_forces(self):
        """Sum measured normal contact forces at each tip for the live display."""
        pads = {self.model.geom(f"pad_{side}").id: 0.0 for side in ("left", "right")}
        for i, contact in enumerate(self.data.contact):
            for geom in contact.geom:
                if geom in pads:
                    mj.mj_contactForce(self.model, self.data, i, self._force)
                    pads[geom] += float(self._force[0])
        return tuple(pads.values())

    def stop_forces(self):
        """Left and right support reactions in newtons for the spectator display."""
        forces = [0.0, 0.0]
        for i, contact in enumerate(self.data.contact):
            for geom in contact.geom:
                if geom in self.stops:
                    mj.mj_contactForce(self.model, self.data, i, self._force)
                    forces[self.stops[geom]] += float(self._force[0])
        return tuple(forces)

    def _carry(self, cube, source, destination, *, pickup_pitch=0.0, drop_pitch=0.0):
        """Transfer through finger contacts while the beam remains free."""
        from_table = source[2] < 0.1
        above = np.asarray(source) + 0.035 * _normal(pickup_pitch)
        self._move((*above[:2], CLEAR), 1300, pitch=pickup_pitch)
        self._move(above, 1250 if from_table else 820, pitch=pickup_pitch)
        self._move(source, 460, pitch=pickup_pitch)
        self._move(source, 300, CLOSED, pickup_pitch)
        if not self._gripped(cube):
            self.reason = "missed_grasp"
            return
        self._move((*above[:2], CLEAR), 1590 if from_table else 1190, CLOSED, pickup_pitch)
        if not self._gripped(cube):
            self.reason = "dropped"
            return
        normal = _normal(drop_pitch)
        # Release directly above the mark. An offset along the normal of
        # the tilted surface would move the landing point downhill.
        dock = np.asarray(destination) + (0.0, 0.0, 0.001)
        above = dock + 0.035 * normal
        self._move((*above[:2], CLEAR), 1740, CLOSED, drop_pitch)
        if not self._gripped(cube):
            self.reason = "dropped"
            return
        self._move(above, 730 if from_table else 1300, CLOSED, drop_pitch)
        self._move(dock, 550, CLOSED, drop_pitch)
        if not self._gripped(cube):
            self.reason = "dropped"
            return
        if not from_table:
            self._move(dock, 300)
            self._move((*destination[:2], CLEAR), 1480)
            self._move(PARK, 1490)

    def _withdraw(self):
        dock, tilt = self.position, self.pitch
        yield from self._stroke(dock, OPEN_MS, RELEASE_GAP, tilt)
        yield from self._stroke(dock + 0.10 * _normal(tilt), 420, RELEASE_GAP, tilt)

    def _unload(self):
        # Continue a short probe's unfinished withdrawal. The loaded beam
        # settles entirely through hinge damping, gravity and pad contacts.
        self.contact_tick = None
        for _ in self.withdrawal:
            self._tick()
        self.withdrawal = None
        self._move(PARK, 1490)
        stable = 0
        for _ in range(3000):
            self._tick()
            stable = stable + 1 if abs(self.pivot.qvel[0]) < 0.003 else 0
            if stable >= 100:
                break
        cube = self.loaded
        if self.cubes[cube].xpos[2] < 0.075:
            # A cube can fall after the probe window, during withdrawal.
            self.reason = "dropped"
            return
        # The pick skill observes the actual pose, including any slip. No
        # torque is applied to the beam and no object poses are reset.
        pitch = float(self.pivot.qpos[0])
        source = self.cubes[cube].xpos.copy()
        self.loaded = None
        self._carry(cube, source, scene.HOME[cube], pickup_pitch=pitch)

    def _mat_load(self):
        """Track all loose cube loads, even outside the policy's probe window."""
        contacts = self.data.contact.geom
        total = 0.0
        for index, side in zip(*np.nonzero(contacts == self.mat), strict=True):
            if contacts[index, 1 - side] in self.cube_ids:
                mj.mj_contactForce(self.model, self.data, index, self._force)
                total += max(0.0, float(self._force[0]))
        self.peak_mat = max(self.peak_mat, total)
        self.mat_window.append(total)
        if len(self.mat_window) == self.mat_window.maxlen:
            mean = sum(self.mat_window) / len(self.mat_window)
            self.peak_mat_20ms = max(self.peak_mat_20ms, mean)

    def _supported(self, cube):
        """Preserve the v5 per-point measurement for replay of earlier trials."""
        geom = self.cube_ids[cube]
        supported = False
        for index, contact in enumerate(self.data.contact):
            a, b = contact.geom
            if (a == geom and b == self.mat) or (a == self.mat and b == geom):
                mj.mj_contactForce(self.model, self.data, index, self._force)
                self.peak = max(self.peak, float(self._force[0]))
                supported |= self._force[0] > 0
        return supported

    def _measure(self, final):
        cube = self.loaded
        self.trace = []
        self.contact_tick = None
        steps = (5000 if final else self.layout.window_ms) // 2

        self.withdrawal = self._withdraw()
        start = self.ticks
        while True:
            next(self.withdrawal, None)
            self._tick()
            supported = self._supported(cube)
            if self.contact_tick is None:
                if supported:
                    self.contact_tick = self.ticks
                elif self.ticks - start >= OPEN_MS // 2:  # fingers fully open, no load
                    self.reason = "dropped"
                    return
                continue
            elapsed = self.ticks - self.contact_tick
            if elapsed % 20 == 0:
                self.trace.append(round(self.angle, 2))
            if self.cubes[cube].xpos[2] < 0.075:
                self.reason = "dropped"
                return
            if final:
                level = abs(self.angle) <= ANGLE_DEG and abs(degrees(self.pivot.qvel[0])) < 1
                clear = not any(self.pad_forces())
                self.dwell = self.dwell + 2 if level and supported and clear else 0
            if elapsed >= steps or self.dwell >= HOLD_MS:
                break
        if final:
            if self.layout.masses[cube] != max(self.layout.masses):
                self.reason = "wrong_cube"
            else:
                self.reason = "success" if self.dwell >= HOLD_MS else "unbalanced"

    def step(self, action):
        if self.done:
            raise RuntimeError("The episode already ended")
        if not valid_action(action):
            raise ValueError("Expected 'probe ID MM' or 'place ID MM' with ID 0–2 and MM 50–250")
        op, index, distance = action.split()
        cube, mm = int(index), int(distance)
        if self.layout.level == 1 and mm not in MARKS:
            raise ValueError("Use marked distances 80, 160 or 240 mm on level 1")
        final = op == "place"
        if not final:
            self.probes += 1
            if self.probes > self.layout.probe_limit:
                self.reason = "probe_budget"
                return
        if self.loaded is not None:
            self._unload()
            if self.done:
                return
        if final and self.layout.final_reference_mm != 240:
            for i in range(1, 251):
                u = i / 250
                self.motor.ctrl[0] = (
                    (240 - self.layout.final_reference_mm) / 1000 * (3 - 2 * u) * u * u
                )
                self._tick()
        pitch = float(self.pivot.qpos[0])
        self.station = release_position(mm, pitch)
        self._carry(cube, scene.HOME[cube], self.station, drop_pitch=pitch)
        if self.done:
            return
        self.loaded = cube
        self._measure(final)
        mj.mj_forward(self.model, self.data)
        if any(w.number for w in self.data.warning) or not np.isfinite(self.data.qpos).all():
            self.reason = "invalid_physics"

    def result(self):
        return {
            "success": self.reason == "success",
            "reason": self.reason or "stopped",
            "probes": self.probes,
            "final_angle_deg": round(self.angle, 4),
            "dwell_ms": self.dwell,
            "peak_force_n": round(self.peak, 4),
            "peak_mat_normal_n": round(self.peak_mat, 4),
            "peak_mat_20ms_n": round(self.peak_mat_20ms, 4),
            "time_s": round(self.data.time, 3),
            "scene_sha256": self.scene_hash,
        }


class BalanceOracle:
    """Privileged solvability check. The simulator still scores physical contact."""

    def __init__(self, layout):
        self.layout = layout

    def act(self, obs):
        layout = self.layout
        cube = int(np.argmax(layout.masses))
        moment = layout.reference * layout.final_reference_mm - 40 * layout.trim_x
        return f"place {cube} {round(moment / layout.masses[cube])}"
