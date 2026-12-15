"""Handle pickup, rigid tray motion and free rolling contact in MuJoCo."""

import hashlib

import mujoco as mj
import numpy as np

from linked_mazes.arm import ARM_GROUP, HEIGHT, ArmDrive, arm_scene

from .layout import GOAL, solve, xy
from .scene import HANDLE, WALL_HEIGHT, xml

GOAL_XY = np.array(xy(GOAL))
MAX_TILT = 0.14
LIFT = 0.064
BUDGET = 600
TRAY_OFFSET = np.array([0.0, HANDLE[1], HEIGHT])


def _pose(target):
    z, roll, pitch = target
    quat = np.empty(4)
    mj.mju_euler2Quat(quat, np.array([roll, pitch, 0.0]), "xyz")
    wrist = np.empty(3)
    mj.mju_rotVecQuat(wrist, TRAY_OFFSET, quat)
    wrist[2] += z
    return wrist, quat


class MarbleTrial:
    """A prealigned pickup. The tray stays on its stand until the tool reaches the handle."""

    def __init__(self, layout, *, arm=None, on_frame=None):
        source = arm_scene(xml(layout), arm, pickup=True)
        self.scene_hash = hashlib.sha256(source.encode()).hexdigest()
        self.model = m = mj.MjModel.from_xml_string(source)
        self.data = d = mj.MjData(m)
        self.drive = ArmDrive(m, arm) if arm else None
        self.target = np.array([0.032, 0.0, 0.0])
        self.adapter = m.body("adapter").id
        self.board = m.body("carriage").id
        self.grip = m.equality("grip").id
        self.stand = m.equality("stand").id
        self.deck = {i for i in range(m.ngeom) if m.geom(i).name.startswith("deck_")}
        if self.drive:
            for check in (
                [0.0, 0.0, 0.0],
                [LIFT, 0.0, 0.0],
                [LIFT, MAX_TILT, 0.0],
                [LIFT, 0.0, MAX_TILT],
            ):
                if self.drive.solve_pose(*_pose(check)) is None:
                    raise ValueError(
                        "This arm cannot lift and tilt the tray. Check --home and the selected links"
                    )
        initial = self._command()
        if initial is None:
            raise ValueError("Arm cannot reach the tray handle")
        d.qpos[-m.nu :] = d.ctrl[:] = initial
        mj.mj_forward(m, d)
        self.reason = ""
        self.grasped = self.lifted = False
        self.steps = self.dwell = self.contact_steps = 0
        self.peak = 0.0
        self._force = np.zeros(6)
        self.renderer = None
        self.on_frame = on_frame
        self.local = self._local()
        self.velocity = np.zeros(2)

    @property
    def done(self):
        return bool(self.reason)

    def _command(self):
        if self.drive:
            return self.drive.solve_pose(*_pose(self.target))
        return self.target

    def _local(self):
        d = self.data
        return d.xmat[self.board].reshape(3, 3).T @ (d.qpos[3:6] - d.xpos[self.board])

    def proprio(self):
        d = self.data
        return [
            float(d.xpos[self.adapter, 2] - HEIGHT),
            *d.qpos[:3].tolist(),
            *d.qvel[1:3].tolist(),
        ]

    def marble(self):
        return self.local[:2].tolist() + self.velocity.tolist()

    def image(self):
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model, height=640, width=640)
        options = mj.MjvOption()
        options.geomgroup[ARM_GROUP] = 0
        self.renderer.update_scene(self.data, camera="top", scene_option=options)
        return self.renderer.render()

    def video_frame(self):
        board = self.image()
        self.renderer.update_scene(self.data, camera="arm" if self.drive else "detail")
        return np.hstack([self.renderer.render(), board])

    def close(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None

    def _tick(self, grip, destination):
        d, m = self.data, self.model
        if (
            not self.grasped
            and grip > 0
            and np.linalg.norm(d.xpos[self.adapter] - TRAY_OFFSET) < 0.001
        ):
            d.eq_active[self.grip] = True
            d.eq_active[self.stand] = False
            self.grasped = True
        if self.grasped and grip < 0:
            d.eq_active[self.grip] = False
            self.grasped = False
            self.reason = "released"
            return False
        # Rate-limit the tool and leave room for the corners to clear the stand.
        desired = destination.copy()
        if not self.grasped or d.qpos[0] < 0.04:
            desired[1:] = 0.0
        self.target += np.clip(
            desired - self.target, (-0.00011, -0.0012, -0.0012), (0.00011, 0.0012, 0.0012)
        )
        command = self._command()
        if command is None:
            self.reason = "ik_failure"
            return False
        d.ctrl[:] = command
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            self.reason = "invalid_physics"
            return False
        position = self._local()
        self.velocity = (position[:2] - self.local[:2]) * 1000
        self.local = position
        touched = False
        for i, contact in enumerate(d.contact):
            mj.mj_contactForce(m, d, i, self._force)
            self.peak = max(self.peak, float(self._force[0]))
            touched |= not any(g in self.deck for g in contact.geom)
        raised = self.grasped and d.qpos[0] >= 0.04
        self.lifted |= bool(raised)
        if position[2] < -0.003:
            self.reason = "fell_through"
        elif position[2] > WALL_HEIGHT or np.max(abs(position[:2])) > 0.11:
            self.reason = "marble_lost"
        elif self.lifted and d.qpos[0] < 0.035:
            self.reason = "lowered"
        still = (
            raised
            and np.linalg.norm(position[:2] - GOAL_XY) <= 0.008
            and np.linalg.norm(self.velocity) < 0.015
        )
        self.dwell = self.dwell + 1 if still else 0
        if not self.done and self.dwell >= 400:
            self.reason = "success"
        return touched

    def step(self, action):
        if self.done:
            raise RuntimeError("The episode already ended")
        a = np.asarray(action)
        if (
            a.shape != (4,)
            or a.dtype.kind not in "iuf"
            or any(isinstance(v, (bool, np.bool_)) for v in action)
            or not np.isfinite(a).all()
            or np.max(np.abs(a.astype(float))) > 1
        ):
            raise ValueError("Expected four finite values [grip, lift, roll, pitch] in [-1, 1]")
        grip, lift, roll, pitch = a.astype(float)
        destination = np.array([(lift + 1) * LIFT / 2, roll * MAX_TILT, pitch * MAX_TILT])
        self.steps += 1
        touched = False
        for _ in range(50):
            touched |= self._tick(grip, destination)
            if self.on_frame and round(self.data.time * 1000) % 40 == 0:
                self.on_frame(self)
            if self.done:
                break
        self.contact_steps += int(touched)
        if not self.done and self.steps >= BUDGET:
            self.reason = "control_budget"

    def result(self):
        return {
            "success": self.reason == "success",
            "reason": self.reason or "stopped",
            "steps": self.steps,
            "grasped": self.grasped,
            "lifted": self.lifted,
            "time_s": round(self.data.time, 3),
            "peak_force_n": round(self.peak, 4),
            "contact_steps": self.contact_steps,
            "goal_error_mm": round(float(np.linalg.norm(self.local[:2] - GOAL_XY)) * 1000, 4),
            "dwell_ms": self.dwell,
            "scene_sha256": self.scene_hash,
        }


class MarbleReference:
    """Plan a route once, then brake into each turn using measured marble motion."""

    def __init__(self, layout):
        path = solve(layout)
        corners = [b for a, b, c in zip(path, path[1:], path[2:]) if a[0] != c[0] and a[1] != c[1]]
        self.points = [np.array(xy(cell)) for cell in corners + [GOAL]]
        self.index = 0

    def act(self, obs):
        if not obs["grasped"]:
            return [1.0, -1.0, 0.0, 0.0]
        if obs["proprio"][1] < 0.06:
            return [1.0, 1.0, 0.0, 0.0]
        ball = np.asarray(obs["marble"])
        error = self.points[self.index] - ball[:2]
        if (
            self.index + 1 < len(self.points)
            and np.linalg.norm(error) < 0.004
            and np.linalg.norm(ball[2:]) < 0.033
        ):
            self.index += 1
            error = self.points[self.index] - ball[:2]
        x, y = np.clip(52 * error - 12 * ball[2:], -0.75, 0.75)
        return [1.0, 1.0, -float(y), float(x)]
