"""Handle pickup, rigid tray motion and free rolling contact in MuJoCo."""

import hashlib
from collections import deque
from functools import partial

import mujoco as mj
import numpy as np

from reasoning_bench.workbench import Cameras

from .bimanual import ANCHORS, HEIGHT, MAX_TILT, SIDES, TwoArms, scene, tray_angles
from .layout import GOAL, _edge, solve, xy
from .scene import HALF_SPAN, WALL_HEIGHT, xml

GOAL_XY = np.array(xy(GOAL))
LIFT = 0.064
MAX_LIFT = 0.068
BUDGET = 600


def handles(z, roll=0.0, pitch=0.0):
    """Normalized hand heights for a requested centre height and tray pitch."""
    diff = HALF_SPAN * np.sin(pitch) * np.cos(roll)
    return [1.0, 1.0, (z - diff) / 0.045 - 1.0, (z + diff) / 0.045 - 1.0, roll / MAX_TILT]


class MarbleTrial:
    """A prealigned pickup. The tray stays on its stand until the tool reaches the handle."""

    _scene = staticmethod(scene)
    _board_light = "maze"

    def __init__(
        self,
        layout,
        *,
        arm=None,
        on_frame=None,
        step_limit=BUDGET,
        occlusion="none",
        camera_only=False,
        lighting=None,
        ball="solid",
    ):
        if lighting is not None and (lighting != "panel" or not camera_only):
            raise ValueError("Panel lighting requires camera-only Marble Maze")
        self.lighting = lighting
        # Only unscored demonstrations opt out of the action budget.
        self.step_limit = step_limit
        self.runoff = bool(getattr(layout, "runoff", ()))
        self.grooves = getattr(layout, "grooves", False)
        self.turnstile = getattr(layout, "gate", None) is not None
        if ball == "shell" and self.runoff:
            source, self.model = self._scene(
                layout, arm, occlusion=occlusion, build_xml=partial(xml, ball=ball)
            )
        elif ball == "solid":
            source, self.model = self._scene(layout, arm, occlusion=occlusion)
        else:
            raise ValueError("Choose solid, or shell on a runoff board")
        if camera_only:
            from .optics import configure

            configure(self.model)
        self.exposures = deque(maxlen=3)
        self.scene_hash = hashlib.sha256(source.encode()).hexdigest()
        m = self.model
        self.data = d = mj.MjData(m)
        self.drive = TwoArms(m, arm) if arm else None
        self.target = np.array([0.032, 0.0, 0.0])
        self.adapters = [m.body(side + "_adapter").id for side in SIDES]
        self.board = m.body("carriage").id
        # A joint on the tray may precede the ball in qpos. Four Marbles has
        # its own position reader and four separately named spheres.
        self.ball_geom = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "marble")
        if self.ball_geom >= 0:
            start = m.joint("marble").qposadr[0]
            self.ball_xyz = slice(start, start + 3)
        self.grips = [m.equality(side + "_grip").id for side in SIDES]
        self.stand = m.equality("stand").id
        self.deck = {i for i in range(m.ngeom) if m.geom(i).name.startswith("deck_")}
        self.grasped = self.lifted = False
        initial = self._initial(arm)
        if initial is None:
            raise ValueError("Arm cannot reach the tray handle")
        positions = self.drive.positions if self.drive else slice(-m.nu, None)
        d.qpos[positions] = d.ctrl[:] = initial
        mj.mj_forward(m, d)
        self.reason = ""
        self.closed = [False, False]
        self.steps = self.dwell = self.contact_steps = 0
        self.peak = 0.0
        self._force = np.zeros(6)
        self.cameras = Cameras(lighting=None if camera_only else self._board_light)
        self.on_frame = on_frame
        self.local = self._local()
        self.velocity = np.zeros_like(self.local[..., :2])

    @property
    def done(self):
        return bool(self.reason)

    def _initial(self, arm):
        if self.drive:
            for label, check in (
                ("pickup", [0.0, 0.0, 0.0]),
                ("lift", [LIFT, 0.0, 0.0]),
                ("roll", [LIFT, MAX_TILT, 0.0]),
                ("pitch", [LIFT, 0.0, MAX_TILT]),
            ):
                command = self.drive.command(check)
                if command is None:
                    raise ValueError(
                        f"This arm cannot lift and tilt the tray (IK failed at {label}). "
                        "Check --home and the selected links. Each wrist must match "
                        "both the position and orientation of its rigid handle."
                    )
                if label == "lift":
                    self.encoder_zero = command.copy()
        return self._command()

    def _command(self):
        if self.drive:
            if self.grasped:
                return self.drive.loaded_command(self.data, self.target)
            return self.drive.command(self.target)
        return np.tile(self.target, 2)

    def _local(self):
        d = self.data
        return d.xmat[self.board].reshape(3, 3).T @ (d.qpos[self.ball_xyz] - d.xpos[self.board])

    def proprio(self):
        d = self.data
        rotation = d.xmat[self.board].reshape(3, 3)
        roll, pitch = tray_angles(rotation)
        return [
            *(d.xpos[self.adapters, 2] - HEIGHT).tolist(),
            float(d.qpos[2]),
            float(roll),
            float(pitch),
            *d.qvel[3:5].tolist(),
        ]

    def wrist_loads(self):
        """Vertical reaction of each handle weld on the tray, in world-frame newtons."""
        d = self.data
        mask = d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY
        loads = []
        for grip in self.grips:
            rows = np.flatnonzero(mask & (d.efc_id == grip))
            loads.append(float(d.efc_force[rows[2]]) if len(rows) else 0.0)
        return loads

    def marble(self):
        return self.local[:2].tolist() + self.velocity.tolist()

    def image(self):
        if self.lighting == "panel":
            from .optics import panel

            return panel(self.cameras.top_scene(self.data))
        return self.cameras.observation(self.data)

    def capture(self):
        """One exposure per simulation instant, shared by requests and feedback."""
        now = round(self.data.time * 1000)
        if not self.exposures or self.exposures[-1][0] != now:
            self.exposures.append((now, self.image().copy()))

    def video_frame(self):
        board = self.image()
        return np.hstack((self.cameras.overview(self.data, self.drive), board))

    def close(self):
        self.cameras.close()

    def _tick(self, grips, destination):
        d = self.data
        for i, grip in enumerate(grips):
            if grip < 0:
                d.eq_active[self.grips[i]] = False
                self.closed[i] = False
                if self.grasped:
                    self.grasped = False
                    self.reason = "released"
                    return False
            if (
                not self.closed[i]
                and grip > 0
                and np.linalg.norm(d.xpos[self.adapters[i]] - ANCHORS[i]) < 0.001
            ):
                d.eq_active[self.grips[i]] = True
                self.closed[i] = True
        self.grasped = all(self.closed)
        if self.grasped:
            d.eq_active[self.stand] = False
        # The stand stays locked until both hands close. Clear it before tilting.
        desired = destination.copy()
        if not self.grasped or d.qpos[2] < 0.04:
            desired[1:] = 0.0
        if not self.grasped and any(self.closed):
            desired[0] = 0.0
        self.target += np.clip(
            desired - self.target, (-0.00011, -0.0012, -0.0012), (0.00011, 0.0012, 0.0012)
        )
        command = self._command()
        if command is None:
            self.reason = "ik_failure"
            return False
        return self._advance(command)

    def _integrate(self):
        mj.mj_step(self.model, self.data)

    def _advance(self, command):
        d, m = self.data, self.model
        d.ctrl[:] = command
        self._integrate()
        mj.mj_forward(m, d)
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            self.reason = "invalid_physics"
            return False
        position = self._local()
        self.velocity = (position[..., :2] - self.local[..., :2]) * 1000
        self.local = position
        touched = False
        for i, contact in enumerate(d.contact):
            # The contact-stand condition also resolves frame loads. They are
            # distinct from the ball impacts reported by the maze task.
            if self.ball_geom >= 0 and self.ball_geom not in contact.geom:
                continue
            mj.mj_contactForce(m, d, i, self._force)
            self.peak = max(self.peak, float(self._force[0]))
            touched |= not any(g in self.deck for g in contact.geom)
        raised = self.grasped and d.qpos[2] >= 0.04
        self.lifted |= bool(raised)
        self._evaluate(raised)
        return touched

    def _evaluate(self, raised):
        position, d = self.local, self.data
        if position[2] < -0.003:
            self.reason = "fell_through"
        elif position[2] > WALL_HEIGHT or np.max(abs(position[:2])) > 0.11:
            self.reason = "marble_lost"
        elif self.lifted and d.qpos[2] < 0.035:
            self.reason = "lowered"
        still = (
            raised
            and np.linalg.norm(position[:2] - GOAL_XY) <= 0.008
            and np.linalg.norm(self.velocity) < 0.015
        )
        self.dwell = self.dwell + 1 if still else 0
        if not self.done and self.dwell >= 400:
            self.reason = "success"

    def step(self, action):
        if self.done:
            raise RuntimeError("The episode already ended")
        a = np.asarray(action)
        if (
            a.shape != (5,)
            or a.dtype.kind not in "iuf"
            or any(isinstance(v, (bool, np.bool_)) for v in action)
            or not np.isfinite(a).all()
            or np.max(np.abs(a.astype(float))) > 1
        ):
            raise ValueError(
                "Expected five finite values [left_grip, right_grip, left_lift, right_lift, roll] in [-1, 1]"
            )
        left, right, lift_l, lift_r, tilt = a.astype(float)
        roll = tilt * MAX_TILT
        pitch = np.arcsin((lift_r - lift_l) * 0.045 / (2 * HALF_SPAN * np.cos(roll)))
        destination = np.array(
            [
                min(MAX_LIFT, (lift_l + lift_r + 2) * 0.0225),
                roll,
                np.clip(pitch, -MAX_TILT, MAX_TILT),
            ]
        )
        self._run_ticks((left, right), destination)

    def _run_ticks(self, grips, destination):
        self.steps += 1
        touched = False
        for _ in range(50):
            touched |= self._tick(grips, destination)
            if self.on_frame and round(self.data.time * 1000) % 40 == 0:
                self.on_frame(self)
            if self.done:
                break
        self.contact_steps += int(touched)
        if not self.done and self.step_limit is not None and self.steps >= self.step_limit:
            self.reason = "control_budget"

    def _metrics(self):
        return {"goal_error_mm": round(float(np.linalg.norm(self.local[:2] - GOAL_XY)) * 1000, 4)}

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
            **self._metrics(),
            "dwell_ms": self.dwell,
            "scene_sha256": self.scene_hash,
        }


def sensor_readings(trial, obs):
    """Finite sensor bins limit position inference from microscopic load deflections."""

    def quantize(values, spacing, origin=0):
        counts = np.rint((np.asarray(values) - origin) / spacing)
        return (np.round(origin + counts * spacing, 6) + 0.0).tolist()

    sample = {
        "proprio": quantize(obs["proprio"], [0.0005] * 3 + [0.001] * 2 + [0.01] * 2),
        "wrist_load_n": quantize(obs["wrist_load_n"], 0.05),
    }
    if "robot" in obs:
        arm = obs["robot"]
        sample["robot"] = {
            **arm,
            # The encoder origin is the calibrated home or the assisted level pose.
            "qpos": quantize(arm["qpos"], 0.002, trial.encoder_zero),
            "qvel": quantize(arm["qvel"], 0.02),
        }
    return sample


def camera_readings(trial, obs):
    """Robot measurements and a short image sequence, without object telemetry."""
    trial.capture()
    times, frames = zip(*trial.exposures, strict=True)
    return {
        **sensor_readings(trial, obs),
        "rgb": frames[-1].copy(),
        "rgb_history": [frame.copy() for frame in frames[:-1]],
        "frame_times_ms": list(times),
        "time_ms": times[-1],
    }


class MarbleReference:
    """Plan a route once, then brake into each turn using measured marble motion."""

    def __init__(self, layout):
        path = solve(layout)
        waypoints = [path[0]]
        for a, b, c in zip(path, path[1:], path[2:]):
            if a[0] == c[0] or a[1] == c[1]:
                continue
            # Bleed off speed one cell before a narrow turn on a long approach.
            if _edge(b, c) in layout.slots and waypoints[-1] != a:
                waypoints.append(a)
            waypoints.append(b)
        self.points = [np.array(xy(cell)) for cell in waypoints[1:] + [GOAL]]
        self.index = 0
        self.steering = self.gentle = False

    def act(self, obs):
        if not obs["grasped"]:
            return handles(0.0)
        # A wrist near its torque limit loses height on sharp reversals.
        # Reduce the gain after a 4 mm tracking error and allow smaller
        # height excursions without interrupting every braking command.
        height = obs["proprio"][2]
        if self.steering and abs(height - LIFT) > 0.004:
            self.gentle = True
        if height < (0.052 if self.gentle else 0.060):
            return handles(LIFT)
        self.steering = True
        ball = np.asarray(obs["marble"])
        error = self.points[self.index] - ball[:2]
        if (
            self.index + 1 < len(self.points)
            and np.linalg.norm(error) < 0.004
            and np.linalg.norm(ball[2:]) < 0.033
        ):
            self.index += 1
            error = self.points[self.index] - ball[:2]
        if self.gentle:
            kp, kd, limit = 11, 4.5, 0.30
        else:
            kp, kd = (15, 5) if self.index == len(self.points) - 1 else (32, 8.5)
            limit = 0.60
        x, y = np.clip(kp * error - kd * ball[2:], -limit, limit)
        return handles(LIFT, -y * MAX_TILT, x * MAX_TILT)
