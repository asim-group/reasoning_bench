"""One arm makes reversible measurements and a single irreversible placement."""

import hashlib
from math import degrees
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


def release_position(mm):
    _, y, z = scene.PIVOT
    return (mm / 1000, y, z + scene.MAT_TOP + scene.HALF + 0.0004)


def _build(layout, arm):
    root = ET.fromstring(scene.xml(layout))
    add_arm(root, arm)
    source = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(source, assets=mesh_assets(arm))
    finish_wood(model)
    scene.finish_materials(model)
    return model, hashlib.sha256(source.encode()).hexdigest()


class BalanceTrial:
    def __init__(self, layout, *, arm=None, on_frame=None):
        self.layout = layout
        self.model, self.scene_hash = _build(layout, arm)
        self.data = d = mj.MjData(self.model)
        self.hand = BalanceArm(self.model, arm)
        self.drive = self.hand if arm else None
        self.position = PARK.copy()
        self.opening = OPEN
        self.hand.initialize(d, self.position, self.opening)
        self.pivot = d.joint("pivot")
        self.motor = d.actuator("reference_motor")
        self.cubes = [d.body(f"cube{i}") for i in range(3)]
        self.mat = self.model.geom("mat").id
        self.cube_ids = [self.model.geom(f"cube{i}").id for i in range(3)]
        self.on_frame = on_frame
        self.cameras = Cameras()
        self.reason = ""
        self.loaded = None
        self.station = None
        self.probes = self.dwell = self.ticks = 0
        self.trace = []
        self.peak = 0.0
        self._force = np.zeros(6)
        self.axis = self.model.joint("pivot").dofadr[0]
        self.brake = 0.0
        self.contact_tick = None
        self.withdrawal = None
        mj.mj_forward(self.model, d)

    @property
    def done(self):
        return bool(self.reason)

    @property
    def angle(self):
        return degrees(self.pivot.qpos[0])

    def image(self):
        return self.cameras.observation(self.data)

    def video_frame(self):
        return np.hstack((self.cameras.overview(self.data, self.drive), self.image()))

    def close(self):
        self.withdrawal = None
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
        # During measurement only the passive end-stop damper can add torque.
        d.qfrc_applied[self.axis] = (
            scene.bumper_torque(self.pivot.qpos[0], self.pivot.qvel[0])
            if self.brake is None
            else 500 * (self.brake - self.pivot.qpos[0]) - 5 * self.pivot.qvel[0]
        )
        self.hand.drive(d)
        mj.mj_step(self.model, d)
        self.ticks += 1
        if self.on_frame and self.ticks % 20 == 0:
            self.on_frame(self)

    def _move(self, destination, ms, gap=OPEN):
        for _ in self._stroke(destination, ms, gap):
            self._tick()

    def _stroke(self, destination, ms, gap=OPEN):
        """Set the actuator targets for one physics step at each iteration."""
        # Minimum-jerk Cartesian stroke. Solve IK at 100 Hz and interpolate
        # joint references at 500 Hz. Each step integrates the actuators.
        start, opening = self.position, self.opening
        delta = np.asarray(destination) - start
        ticks = ms // 10
        hand = self.hand
        prev = hand.target
        for i in range(1, ticks + 1):
            u = i / ticks
            s = u**3 * (10 + u * (-15 + 6 * u))
            self.position = start + delta * s
            next_q = hand.solve(self.position)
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

    def _carry(self, cube, source, destination):
        # The only coupling between the weight and the tool is contact.
        # Approach slowly for the last 35 mm on each end of the transfer.
        self._move((*source[:2], CLEAR), 1300)
        self._move((*source[:2], source[2] + 0.035), 1250 if source[2] < 0.1 else 600)
        self._move(source, 460)
        self._move(source, 300, CLOSED)
        if not self._gripped(cube):
            self.reason = "missed_grasp"
            return
        self._move((*source[:2], CLEAR), 1590 if source[2] < 0.1 else 840, CLOSED)
        if not self._gripped(cube):
            self.reason = "dropped"
            return
        self._move((*destination[:2], CLEAR), 1740, CLOSED)
        if not self._gripped(cube):
            self.reason = "dropped"
            return
        dock = (*destination[:2], destination[2] + (0.001 if destination[2] < 0.1 else 0.00035))
        self._move((*destination[:2], dock[2] + 0.035), 1300 if dock[2] < 0.1 else 610, CLOSED)
        self._move(dock, 550, CLOSED)
        if not self._gripped(cube):
            self.reason = "dropped"
            return
        # Return trips finish on the table. On the beam, _measure opens
        # the hand so that the initial load transfer is part of the trial.
        if dock[2] < 0.1:
            self._move(dock, 300)
            self._move((*destination[:2], CLEAR), 1480)
            self._move(PARK, 1490)

    def _withdraw(self):
        # A short probe may finish during this stroke. Resume it with the
        # exact same actuator trajectory as the brake levels the beam.
        dock = self.position
        yield from self._stroke(dock, OPEN_MS, RELEASE_GAP)
        # A weight riding the rising right side arcs back toward the pivot.
        # Bias the withdrawal inward to clear its upper left corner.
        yield from self._stroke((dock[0] - 0.010, dock[1], CLEAR), 360, RELEASE_GAP)

    def _unload(self):
        # Match the beam's velocity at handover so a short experiment cannot
        # end with a sudden braking impulse that dislodges the cube. The 10 ms
        # lead offsets the brake's velocity term (5 / 500).
        start = self.pivot.qpos[0]
        speed = self.pivot.qvel[0]
        for i in range(400):
            u = (i + 1) / 400
            self.brake = start * (1 - (3 - 2 * u) * u * u)
            self.brake += speed * (0.01 + 0.8 * u) * max(0, 1 - 2 * u) ** 3
            next(self.withdrawal, None)
            self._tick()
        self.withdrawal = None
        for _ in range(80):
            self._tick()
        cube = self.loaded
        self._carry(cube, self.station, scene.HOME[cube])
        self.loaded = None

    def _supported(self, cube):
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
                # The brake holds the reference only until the mat actually
                # takes load. The very next integration step is passive.
                if supported:
                    self.contact_tick = self.ticks
                    self.brake = None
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
        self.station = release_position(mm)
        self._carry(cube, scene.HOME[cube], self.station)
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
