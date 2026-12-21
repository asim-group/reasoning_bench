"""Incremental joint control of two SO-101 arms around a free tray."""

import hashlib

import mujoco as mj
import numpy as np

from reasoning_bench.native import MODELS

from .bimanual import SIDES
from .control import MarbleTrial

# Protocol limits, in addition to the manufacturer joint ranges, effort and speed.
MAX_DELTA = 0.05
MAX_LOAD = 4.0
MAX_TRAVEL = 0.015
MAX_SLOPE = 0.15
MAX_EFFORT = 1.5
MAX_MOMENT = 0.18
INSPECTION_CAMERAS = ("inspection", "skylight")


def validate_fixture(arm):
    if not (
        arm
        and arm.get("native") == "so101"
        and arm.get("pairing") == "identical"
        and arm.get("passive_pitch")
        and tuple(arm["home"]) == MODELS["so101"][1]
    ):
        raise ValueError("Marble servo requires the standard --robot so101 pair and home pose")


def valid_action(action):
    a = np.asarray(action)
    return (
        a.shape == (12,)
        and a.dtype.kind in "iuf"
        and not any(isinstance(v, (bool, np.bool_)) for v in action)
        and np.all(np.abs(a[:2].astype(float)) <= 1)
        and np.all(np.abs(a[2:].astype(float)) <= MAX_DELTA)
    )


class ServoTrial(MarbleTrial):
    """Use only the requested motor setpoints, including at the first grasp."""

    def __init__(
        self,
        layout,
        *,
        arm,
        camera_only=True,
        camera=None,
        renderer=None,
        wrist_sensors=False,
        union_deck=False,
        **kwargs,
    ):
        validate_fixture(arm)
        if camera not in (None, "perspective", *INSPECTION_CAMERAS):
            raise ValueError("Unknown servo camera")
        if not camera_only:
            raise ValueError("Marble servo requires --camera-only")
        if renderer not in (None, "cycles"):
            raise ValueError("Unknown servo renderer")
        self.renderer = renderer
        if type(union_deck) is not bool or (union_deck and not layout.runoff):
            raise ValueError("Union deck requires a Runoff, Turnstile or Escapement layout")
        self.union_deck = None
        self.start_at_gate = self.check_approach = False
        self.cycles = None
        self.camera = camera
        if type(wrist_sensors) is not bool:
            raise ValueError("wrist_sensors must be a boolean")
        self.wrist_sensors = wrist_sensors
        super().__init__(layout, arm=arm, camera_only=True, **kwargs)
        m = self.model
        if self.camera is not None:
            from .optics import perspective

            mode = kwargs.get("occlusion", "none")
            perspective(m, self.cameras, mode)
            if mode == "hard":
                mj.mj_fwdPosition(m, self.data)
            mj.mj_camlight(m, self.data)
            if self.camera in INSPECTION_CAMERAS:
                from . import inspection

                inspection.configure(self)
        if renderer == "cycles":
            from .cycles import CyclesCamera

            self.cycles = CyclesCamera(self)
        self.bounds = m.jnt_range[m.actuator_trnid[:, 0]].T
        self.handles = [m.geom(side + "_handle").id for side in SIDES]
        self.hinges = [m.joint(side + "_passive_pitch").qposadr[0] for side in SIDES]
        self.max_load = self.max_effort = self.max_speed = self.max_gap = self.max_moment = 0.0
        if wrist_sensors:
            # One trailing 10 ms window of reaction forces and moments.
            self.wrenches = np.zeros((round(0.010 / m.opt.timestep), 2, 6))
            self.wrench_cursor = 0
        if mj.mj_isSparse(m):
            raise ValueError("This servo fixture requires a dense constraint Jacobian")
        if union_deck:
            from .deck import MovingDeck

            self.union_deck = MovingDeck(self)
            self.scene_hash = hashlib.sha256(
                f"union-deck-v1/{self.scene_hash}".encode()
            ).hexdigest()

    def close(self):
        try:
            if self.union_deck is not None:
                self.union_deck.restore()
            if self.cycles is not None:
                self.cycles.close()
        finally:
            super().close()

    def image(self):
        if self.camera == "skylight":
            from . import skylight

            return skylight.image(self)
        if self.camera == "inspection":
            from . import inspection

            return inspection.image(self)
        if self.cycles is not None:
            return self.cycles.image()
        if self.camera is None:
            return super().image()
        from .optics import matte_arms, panel

        renderer = self.cameras.top_scene(self.data)
        matte_arms(self.model, renderer.scene)
        return panel(renderer) if self.lighting == "panel" else renderer.render()

    def video_frame(self):
        """Preserve the standard 1280 × 640 replay format for all policy cameras."""
        frame = super().video_frame()
        if self.camera in INSPECTION_CAMERAS:
            from PIL import Image

            return np.asarray(Image.fromarray(frame).resize((1280, 640), Image.Resampling.LANCZOS))
        return frame

    def _initial(self, arm):
        # The calibrated bases put both pads at the handles at URDF home.
        # The stand stays locked until both independent grip requests arrive.
        self.encoder_zero = np.tile(arm["home"], 2)
        return self.encoder_zero.copy()

    def pad_jacobians(self, encoders):
        """Forward kinematics from the same quantized encoders the policy sees."""
        return self.pad_readings(encoders)["pad_jacobian"]

    def pad_readings(self, encoders):
        """Pad motion comes from the arms, independently of the free tray pose."""
        m = self.model
        scratch = self.drive.arms[0].scratch
        scratch.qpos[self.drive.positions] = encoders
        mj.mj_kinematics(m, scratch)
        mj.mj_comPos(m, scratch)
        matrices = []
        positions = []
        for i, body in enumerate(self.adapters):
            point = scratch.xpos[body] - 0.070 * scratch.xmat[body].reshape(3, 3)[:, 2]
            positions.append(point)
            jac = np.zeros((6, m.nv))
            mj.mj_jac(m, scratch, jac[:3], jac[3:], point, body)
            jac[:3] *= 1000
            matrices.append(jac[:, self.drive.velocities[5 * i : 5 * i + 5]].round(5).tolist())
        packet = {"pad_jacobian": matrices}
        if self.wrist_sensors:
            # Both calibrated gripping points are at z = 30 mm at home.
            midpoint = np.mean(positions, axis=0) * 1000 - [0, 0, 30]
            packet["midpoint_mm"] = (np.rint(midpoint * 2) / 2 + 0.0).tolist()
            # Each row is [Fx, Fy, Fz, Mx, My, Mz] in world axes. The
            # transducers measure the reaction applied to the handles.
            spacing = np.array([0.05] * 3 + [0.002] * 3)
            bins = np.rint(self.wrenches.mean(axis=0) / spacing)
            packet["handle_wrenches"] = ((bins * spacing).round(4) + 0.0).tolist()
        return packet

    def step(self, action):
        if self.done:
            raise RuntimeError("The episode already ended")
        if not valid_action(action):
            raise ValueError("Expected two grips in [-1,1] and ten joint increments in ±0.05 rad")
        values = np.asarray(action, dtype=float)
        self._run_ticks(values[:2], values[2:] / 50)

    def _alignment(self):
        d = self.data
        rotations = d.xmat[self.adapters].reshape(2, 3, 3)
        pads = d.xpos[self.adapters] - 0.070 * rotations[:, :, 2]
        offsets = pads - d.geom_xpos[self.handles]
        gaps = np.linalg.norm(offsets, axis=1)
        twist = np.linalg.norm(rotations - d.xmat[self.board].reshape(3, 3), axis=(1, 2))
        return float(max(gaps)), float(max(twist))

    def _tick(self, grips, increment):
        d = self.data
        if not self.grasped:
            gap, twist = self._alignment()
            if gap > 0.0003 or twist > 0.008 or np.max(abs(d.qvel[self.drive.velocities])) > 0.05:
                self.reason = "misaligned"
                return False
            for i, grip in enumerate(grips):
                if grip != 0:
                    self.closed[i] = bool(grip > 0)
                    d.eq_active[self.grips[i]] = self.closed[i]
            self.grasped = all(self.closed)
            if self.grasped:
                d.eq_active[self.stand] = False
            elif np.any(increment):
                self.reason = "unsecured"
                return False
        elif min(grips) < 0:
            for i, grip in enumerate(grips):
                if grip < 0:
                    d.eq_active[self.grips[i]] = False
                    self.closed[i] = False
            self.grasped = False
            self.reason = "released"
            return False
        command = d.ctrl + increment
        low, high = self.bounds
        if np.any(command < low) or np.any(command > high):
            self.reason = "joint_limit"
            return False
        return self._advance(command)

    def _integrate(self):
        self._servo_step(self._wrench_sample())

    def _wrench_sample(self):
        """Allocate one time bin in the trailing wrist sensor window."""
        if not self.wrist_sensors:
            return None
        sample = self.wrenches[self.wrench_cursor]
        sample.fill(0)
        self.wrench_cursor = (self.wrench_cursor + 1) % len(self.wrenches)
        return sample

    def _servo_step(self, sample):
        """Advance one solver step and accumulate the measured handle wrench."""
        d = self.data
        mj.mj_step(self.model, d)
        if self.union_deck is not None:
            self.union_deck.update()
        if self.check_approach:
            vane = self.model.geom("vane").id
            if any(vane in c.geom for c in d.contact) or abs(d.joint("check").qpos[0]) >= 0.015:
                raise ValueError("Gate contact or stop engagement before takeover")
        # Inspect the loads that generated this step before mj_forward replaces them.
        v = self.drive.velocities
        self.max_speed = max(self.max_speed, float(np.max(abs(d.qvel[v]))))
        effort = d.qfrc_actuator[v] + d.qfrc_gravcomp[v]
        self.max_effort = max(self.max_effort, float(np.max(abs(effort))))
        # Each active weld contributes three translational and three angular
        # constraints. Capture the full force, including tension across the tray.
        for i, active in enumerate(self.closed):
            if active:
                rows = (d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY) & (
                    d.efc_id == self.grips[i]
                )
                forces = d.efc_force[rows]
                self.max_load = max(self.max_load, float(np.linalg.norm(forces[:3])))
                # Map the full constraint wrench to the tray free joint, then
                # shift its origin to the handle centre in the world frame.
                body_moment = d.efc_J.reshape(-1, self.model.nv)[rows, 3:6].T @ forces
                lever = d.geom_xpos[self.handles[i]] - d.xpos[self.board]
                moment = d.xmat[self.board].reshape(3, 3) @ body_moment - np.cross(
                    lever, forces[:3]
                )
                self.max_moment = max(self.max_moment, float(np.linalg.norm(moment)))
                if sample is not None:
                    sample[i, :3] += forces[:3]
                    sample[i, 3:] += moment

    def _evaluate(self, raised):
        d = self.data
        gap, twist = self._alignment()
        self.max_gap = max(self.max_gap, gap)
        low, high = self.bounds
        q = d.qpos[self.drive.positions]
        x, y, z = d.qpos[:3]
        rotation = d.xmat[self.board].reshape(3, 3)
        # The stand top is flush with the resting deck. Test both ends of
        # each support. Allow 1 mm for compliant settling during latch.
        floor = z - 0.1165 * abs(rotation[2, 0]) - 0.112 * abs(rotation[2, 1])
        if self.max_speed > 10 or self.max_effort > MAX_EFFORT:
            self.reason = "motor_limit"
        elif np.any(q < low) or np.any(q > high) or max(abs(d.qpos[self.hinges])) > 0.35:
            self.reason = "joint_limit"
        elif self.max_load > MAX_LOAD or self.max_moment > MAX_MOMENT:
            self.reason = "handle_overload"
        elif gap > 0.001 or twist > 0.025:
            self.reason = "grip_slip"
        elif floor < -0.001:
            self.reason = "stand_interference"
        elif (
            x * x + y * y > MAX_TRAVEL**2
            or z > 0.072
            or np.linalg.norm(d.qvel[:2]) > 0.20
            or abs(d.qvel[2]) > 0.15
            or np.linalg.norm(d.qvel[3:6]) > 1.5
            or rotation[2, 2] < np.cos(MAX_SLOPE)
            or abs(np.arctan2(rotation[1, 0], rotation[0, 0])) > 0.05
        ):
            self.reason = "workspace_limit"
        else:
            super()._evaluate(raised)

    def _metrics(self):
        return {
            **super()._metrics(),
            "peak_handle_force_n": round(self.max_load, 5),
            "peak_handle_moment_nm": round(self.max_moment, 5),
            "peak_effort_nm": round(self.max_effort, 5),
            "peak_joint_speed_rad_s": round(self.max_speed, 5),
            "peak_pad_error_mm": round(self.max_gap * 1000, 5),
        }
