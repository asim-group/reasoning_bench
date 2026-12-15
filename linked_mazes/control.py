"""Continuous carriage control for Linked Mazes. See docs/control.md."""

import math

import mujoco as mj
import numpy as np

from .layout import START, advance, solve
from .scene import SPAN, pose
from .sim import GOALS, Trial

CONTROL_HZ = 20
CONTROL_BUDGET = 25 * CONTROL_HZ
MAX_RATE = (0.08, 0.08, 0.65)
_MAX_LEAD = np.array([0.003, 0.003, 0.025])
_SWEEP_LIMIT = 0.0005


class ContinuousTrial:
    """Integrate requested X, Y and yaw rates into the carriage position servos."""

    def __init__(self, layout, *, on_frame=None, arm=None, occlusion="none"):
        # Share the exact fixture and camera, without exposing discrete motion commands.
        self._rig = Trial(layout, arm=arm, occlusion=occlusion)
        self.drive = self._rig.drive
        self.model = self._rig.model
        self.data = self._rig.data
        self.scene_hash = self._rig.scene_hash
        self.on_frame = on_frame
        self.reason = ""
        self.steps = self.contact_steps = self.dwell = 0
        self.peak = self.penetration = 0.0
        self._force = np.zeros(6)
        self._ticks = round(1 / (CONTROL_HZ * self.model.opt.timestep))
        if self.model.opt.timestep != 0.001:
            raise ValueError("The scoring rules require 1 ms integration steps")

    @property
    def done(self):
        return bool(self.reason)

    def image(self):
        return self._rig.image()

    def video_frame(self):
        return self._rig.video_frame()

    def close(self):
        self._rig.close()

    def proprio(self) -> list[float]:
        """Return measured (x, y, yaw, vx, vy, yaw_rate), in SI units."""
        return self._rig.proprio()

    def _errors(self):
        x, y, yaw = self.data.qpos[:3]
        dx, dy = SPAN / 2 * math.cos(yaw), SPAN / 2 * math.sin(yaw)
        return math.hypot(x - dx - GOALS[0, 0], y - dy), math.hypot(x + dx - GOALS[1, 0], y + dy)

    def _check(self, before):
        d = self.data
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()) or any(
            w.number for w in d.warning
        ):
            self.reason = "invalid_physics"
            return
        # Each pin travels at most the translation plus the rotation arc of the bar.
        # Reject jumps that could skip over a contact between simulation samples.
        dx, dy, da = d.qpos[:3] - before
        if math.hypot(dx, dy) + SPAN / 2 * abs(da) > _SWEEP_LIMIT:
            self.reason = "motion_limit"
            return
        for i in range(d.ncon):
            mj.mj_contactForce(self.model, d, i, self._force)
            self.peak = max(self.peak, float(self._force[0]))
            self.penetration = max(self.penetration, -float(d.contact[i].dist))
        if self.peak > 20 or self.penetration > 0.0005:
            self.reason = "contact_limit"
            return
        settled = (
            max(self._errors()) <= 0.0015
            and max(abs(d.qvel[0]), abs(d.qvel[1])) < 0.005
            and abs(d.qvel[2]) < 0.03
        )
        self.dwell = self.dwell + 1 if settled else 0
        if self.dwell >= 80:
            self.reason = "success"

    def step(self, action) -> None:
        """Apply one normalized velocity command for 50 ms, stopping early at termination."""
        if self.done:
            raise RuntimeError("The episode already ended")
        a = np.asarray(action)
        if (
            a.shape != (3,)
            or a.dtype.kind not in "iuf"
            or any(isinstance(v, (bool, np.bool_)) for v in action)
            or not np.isfinite(a).all()
            or np.any(a < -1)
            or np.any(a > 1)
        ):
            raise ValueError("Expected three finite normalized rates in [-1, 1]")
        d, m = self.data, self.model
        increment = a * MAX_RATE * m.opt.timestep
        self.steps += 1
        touched = False
        for _ in range(self._ticks):
            before = d.qpos[:3].copy()
            # Limit servo windup when pushing against a wall. Only ctrl changes.
            target = self._rig.target
            target[:] = np.clip(target + increment, before - _MAX_LEAD, before + _MAX_LEAD)
            if not self._rig.tick():
                self.reason = "ik_failure"
                break
            # Evaluate contact and positions at the updated state, including the last tick.
            mj.mj_forward(m, d)
            touched |= bool(d.ncon)
            self._check(before)
            if self.on_frame and round(d.time * 1000) % 40 == 0:
                self.on_frame(self)
            if self.done:
                break
        self.contact_steps += int(touched)
        if not self.done and self.steps >= CONTROL_BUDGET:
            self.reason = "control_budget"

    def result(self):
        return {
            "success": self.reason == "success",
            "reason": self.reason or "stopped",
            "steps": self.steps,
            "contact_steps": self.contact_steps,
            "time_s": round(self.data.time, 3),
            "peak_force_n": round(self.peak, 4),
            "max_penetration_mm": round(self.penetration * 1000, 5),
            "goal_errors_mm": [round(e * 1000, 4) for e in self._errors()],
            "scene_sha256": self.scene_hash,
        }


class ContinuousReference:
    """Privileged BFS waypoints followed using only measured pose and velocity."""

    def __init__(self, layout):
        route = solve(layout)
        if not route:
            raise ValueError("ContinuousReference needs a solvable maze")
        self._waypoints = []
        state = START
        for move in route:
            state = advance(layout, state, move)
            self._waypoints.append(pose(state))
        self._index = 0

    def act(self, obs: dict) -> list[float]:
        values = np.asarray(obs["proprio"], dtype=float)
        position, velocity = values[:3], values[3:]
        error = self._waypoints[self._index] - position
        if (
            self._index + 1 < len(self._waypoints)
            and np.all(abs(error) < (0.0001, 0.0001, 0.0008))
            and np.all(abs(velocity) < (0.003, 0.003, 0.03))
        ):
            self._index += 1
            error = self._waypoints[self._index] - position
        # Joint scaling keeps translation and yaw synchronized through a turn.
        rates = (12 * error - 0.35 * velocity) / MAX_RATE
        return (rates / max(1.0, max(abs(rates)))).tolist()
