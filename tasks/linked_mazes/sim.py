"""One physical rollout. After reset only actuator targets change, including recovery."""

import hashlib
import math

import mujoco as mj
import numpy as np

from reasoning_bench.arm import ArmDrive, arm_scene
from reasoning_bench.meshes import ARM_GROUP, mesh_assets

from .layout import START
from .scene import SPAN, pose, xml

DELTAS = {
    ">": (1, 0, 0),
    "<": (-1, 0, 0),
    "U": (0, 1, 0),
    "D": (0, -1, 0),
    "u": (0, 0, 1),
    "d": (0, 0, -1),
}
BUDGET = 48
GOALS = np.array([[-SPAN / 2 + 0.048, 0], [SPAN / 2 + 0.048, 0]])


class Trial:
    """A fixed-height XY/yaw carriage. The discrete executor has no map or planner."""

    def __init__(self, layout, *, on_frame=None, arm=None, occlusion="none"):
        source = xml(layout, occlusion)
        if arm:
            source = arm_scene(source, arm)
        self.scene_hash = hashlib.sha256(source.encode()).hexdigest()
        self.model = mj.MjModel.from_xml_string(source, assets=mesh_assets(arm))
        self.data = mj.MjData(self.model)
        self.state = START
        self.drive = ArmDrive(self.model, arm) if arm else None
        self.target = pose(START) if arm else self.data.ctrl
        self.data.qpos[:3] = self.target[:] = pose(START)
        if self.drive:
            start = self.drive.solve(self.target)
            if start is None:
                raise ValueError("Arm cannot reach the start. Check the selected links and --home")
            self.data.qpos[3:] = self.data.ctrl[:] = start
        self.top_options = mj.MjvOption()
        self.top_options.geomgroup[ARM_GROUP] = 0
        mj.mj_forward(self.model, self.data)
        self.pin_ids = [self.model.geom("pin_" + side).id for side in ("left", "right")]
        self.renderer = None
        self.on_frame = on_frame
        self.reason = ""
        self.moves = ""
        self.blocked = 0
        self.peak = 0.0
        self.dwell = 0
        self.collisions = []

    @property
    def done(self):
        return bool(self.reason)

    def proprio(self):
        return self.data.qpos[:3].tolist() + self.data.qvel[:3].tolist()

    def image(self):
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model, height=352, width=1056)
        self.renderer.update_scene(self.data, camera="top", scene_option=self.top_options)
        return self.renderer.render()

    def video_frame(self):
        board = self.image()
        if self.drive is None:
            return board
        self.renderer.update_scene(self.data, camera="arm")
        return np.vstack([self.renderer.render(), board])

    def tick(self):
        if self.drive:
            command = self.drive.solve(self.target)
            if command is None:
                return False
            self.data.ctrl[:] = command
        mj.mj_step(self.model, self.data)
        return True

    def close(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None

    def _drive(self, target, ticks, recovering=False):
        d, m = self.data, self.model
        start = self.target.copy()
        delta = target - start
        # Smooth acceleration, then a 160 ms settling interval.
        for i in range(1, ticks + 161):
            if i <= ticks:
                u = i / ticks
                self.target[:] = start + delta * (u * u * (3 - 2 * u))
            if not self.tick():
                self.reason = "ik_failure"
                return False
            if self.on_frame and round(d.time * 1000) % 40 == 0:
                self.on_frame(self)
            if d.ncon:
                force = np.zeros(6)
                for k, contact in enumerate(d.contact):
                    mj.mj_contactForce(m, d, k, force)
                    self.peak = max(self.peak, float(force[0]))
                    if contact.dist < -0.0005 or self.peak > 20:
                        self.reason = "contact_limit"
                if self.done or not recovering:
                    return False
            if not np.all(np.isfinite(d.qpos)) or any(w.number for w in d.warning):
                self.reason = "invalid_physics"
                return False
            # mj_step leaves geom_xpos one integration step behind qvel.
            # Reconstruct the two rigidly attached pins from the updated joints.
            x, y, yaw = d.qpos[:3]
            dx = SPAN / 2 * math.cos(yaw)
            dy = SPAN / 2 * math.sin(yaw)
            settled = (
                math.hypot(x - dx - GOALS[0, 0], y - dy) <= 0.0015
                and math.hypot(x + dx - GOALS[1, 0], y + dy) <= 0.0015
                and max(abs(d.qvel[:2])) < 0.005
                and abs(d.qvel[2]) < 0.03
            )
            self.dwell = self.dwell + 1 if settled else 0
            if self.dwell >= 80:
                self.reason = "success"
                mj.mj_forward(m, d)
                return True
        mj.mj_forward(m, d)
        return bool(np.all(np.abs(d.qpos[:3] - target) < [0.00025, 0.00025, 0.002]))

    def move(self, char):
        if self.done:
            raise RuntimeError("The episode already ended")
        if char not in DELTAS:
            raise ValueError(f"Unknown action {char!r}")
        self.moves += char
        nxt = tuple(a + b for a, b in zip(self.state, DELTAS[char]))
        if self._drive(pose(nxt), 240):
            self.state = nxt
        else:
            self.blocked += 1
            self.collisions.append(len(self.moves))
            self.dwell = 0
            if not self.done:
                # A contact can persist for a few milliseconds while the motor brakes.
                # Remove the commanded load and drive back, without changing qpos.
                self.target[:] = self.data.qpos[:3]
                if not self._drive(pose(self.state), 200, recovering=True) and not self.done:
                    self.reason = "retraction_failed"
        if not self.done and len(self.moves) >= BUDGET:
            self.reason = "move_budget"
        return self.state == nxt

    def result(self):
        return {
            "success": self.reason == "success",
            "reason": self.reason or "stopped",
            "moves": self.moves,
            "blocked": self.blocked,
            "blocked_at": self.collisions.copy(),
            "state": self.state,
            "time_s": round(self.data.time, 3),
            "peak_force_n": round(self.peak, 4),
            "scene_sha256": self.scene_hash,
        }
