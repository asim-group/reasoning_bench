"""MuJoCo key presses with force feedback and a synthesized audible resonance."""

import hashlib
import re

import mujoco as mj
import numpy as np

from reasoning_bench.arm import HEIGHT, ArmDrive, arm_scene
from reasoning_bench.meshes import ARM_GROUP, mesh_assets

from .layout import xy
from .scene import highlight, xml

BUDGET = 12
PROBES = 6
TOUCH_HZ = 1000
AUDIO_HZ = 8000
HOVER = np.array([0.0, 0.0, 0.012])
_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _ring(stiffness, force):
    """Excite a synthetic 60 mg resonator with the measured contact force."""
    t = np.arange(AUDIO_HZ // 5) / AUDIO_HZ
    phase = np.sqrt(stiffness / 0.00006) * t
    envelope = (1 - np.exp(-t / 0.001)) * np.exp(-t / 0.065)
    wave = np.sin(phase) + 0.16 * np.sin(2 * phase)
    return (0.8 * force / (1 + force) * envelope * wave).round(6).tolist()


class KeyTrial:
    """A fixed press trajectory, executed by Cartesian servos or an IK-driven arm."""

    def __init__(self, layout, *, arm=None, sensors="both", on_frame=None):
        if sensors not in ("both", "touch", "audio", "none"):
            raise ValueError(f"Unknown key sensors {sensors!r}")
        source = xml(layout)
        if arm:
            source = arm_scene(source, arm)
        self.scene_hash = hashlib.sha256(source.encode()).hexdigest()
        self.model = m = mj.MjModel.from_xml_string(source, assets=mesh_assets(arm))
        self.data = d = mj.MjData(m)
        if m.opt.timestep != 1 / TOUCH_HZ:
            raise ValueError("Blind Keys requires a 1 ms integration step")
        self.drive = ArmDrive(m, arm) if arm else None
        self.target = HOVER.copy()
        d.qpos[6:9] = HOVER
        if self.drive:
            start = self._command()
            if start is None:
                raise ValueError("Arm cannot reach the keyboard hover position")
            d.qpos[-m.nu :] = d.ctrl[:] = start
        else:
            d.ctrl[:] = HOVER
        mj.mj_forward(m, d)
        self.tip = m.geom("tip").id
        self.keys = [m.geom(f"key_{i}").id for i in range(6)]
        self.on_frame = on_frame
        self.renderer = None
        self.options = mj.MjvOption()
        self.options.geomgroup[ARM_GROUP] = 0
        self.reason = ""
        self.probes = self.correct_prefix = self.steps = 0
        self.peak = 0.0
        self.order = layout.order
        self.sensors = sensors
        self._touch = []
        self._audio = []

    def _command(self):
        if self.drive is None:
            return self.target
        x, y, z = self.target
        return self.drive.solve_pose((x, y, z + HEIGHT), _IDENTITY)

    @property
    def done(self):
        return bool(self.reason)

    def proprio(self):
        """Only the tool's pose and velocity at rest, quantized to mm and mm/s."""
        xyz = np.r_[self.data.qpos[6:9], self.data.qvel[6:9]]
        return (xyz.round(3) + 0.0).tolist()

    def readings(self):
        """Previous press only. Enabled channels are empty at the first decision."""
        feedback = {}
        if self.sensors in ("touch", "both"):
            feedback["touch"] = self._touch.copy()
        if self.sensors in ("audio", "both"):
            feedback["audio"] = self._audio.copy()
        return feedback

    def image(self):
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model, height=640, width=640)
        highlight(self.model, self.data)
        self.renderer.update_scene(self.data, camera="top", scene_option=self.options)
        return self.renderer.render()

    def video_frame(self):
        board = self.image()
        self.renderer.update_scene(self.data, camera="arm" if self.drive else "detail")
        return np.hstack((self.renderer.render(), board))

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def _stroke(self, key):
        """Move at clearance, descend, hold, retract, recenter and settle."""
        x, y = xy(key)
        above = np.array([x, y, HOVER[2]])
        down = np.array([x, y, -0.006])
        m, d = self.model, self.data
        force = np.zeros(6)
        trace = []
        travel = 0.0
        for end, ticks, record in (
            (above, 200, False),
            (down, 160, True),
            (down, 80, True),
            (above, 160, True),
            (HOVER, 200, False),
            (HOVER, 200, False),
        ):
            start = self.target.copy()
            delta = end - start
            for tick in range(1, ticks + 1):
                u = tick / ticks
                self.target[:] = start + delta * (u * u * (3 - 2 * u))
                command = self._command()
                if command is None:
                    self.reason = "ik_failure"
                    return
                d.ctrl[:] = command
                mj.mj_step(m, d)
                if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()) or any(
                    w.number for w in d.warning
                ):
                    self.reason = "invalid_physics"
                    return
                normal = 0.0
                for i, contact in enumerate(d.contact):
                    if {contact.geom1, contact.geom2} != {self.tip, self.keys[key]}:
                        self.reason = "wrong_contact"
                        return
                    mj.mj_contactForce(m, d, i, force)
                    normal += float(force[0])
                    self.peak = max(self.peak, normal)
                    if normal > 20 or contact.dist < -0.0005:
                        self.reason = "contact_limit"
                        return
                if record:
                    trace.append(normal)
                    travel = max(travel, -float(d.qpos[key]))
                if self.on_frame and round(d.time * TOUCH_HZ) % 40 == 0:
                    self.on_frame(self)
        mj.mj_forward(m, d)
        if max(trace) < 0.05 or travel < 0.0002:
            self.reason = "missed_key"
        elif d.ncon or self.proprio() != [*HOVER, 0.0, 0.0, 0.0]:
            self.reason = "retraction_failed"
        else:
            self._touch = trace
            self._audio = _ring(m.jnt_stiffness[key], max(trace))

    def step(self, action):
        if self.done:
            raise RuntimeError("The episode already ended")
        if not isinstance(action, str) or not re.fullmatch(r"(tap|play) [0-5]", action):
            raise ValueError("Expected tap 0 through tap 5 or play 0 through play 5")
        key = int(action[-1])
        tap = action.startswith("tap")
        self.steps += 1
        if tap:
            if self.probes >= PROBES:
                self.reason = "probe_limit"
                return
            self.probes += 1
        self._stroke(key)
        if self.done:
            return
        if not tap:
            if key != self.order[self.correct_prefix]:
                self.reason = "wrong_key"
                return
            self.correct_prefix += 1
            if self.correct_prefix == 6:
                self.reason = "success"
                return
        if self.steps >= BUDGET:
            self.reason = "action_budget"

    def result(self):
        return {
            "success": self.reason == "success",
            "reason": self.reason or "stopped",
            "time_s": round(self.data.time, 3),
            "scene_sha256": self.scene_hash,
            "peak_force_n": round(self.peak, 4),
            "probes": self.probes,
            "correct_prefix": self.correct_prefix,
        }


class KeyOracle:
    """Privileged reference that receives the exact order."""

    def __init__(self, layout):
        self.order = iter(layout.order)

    def act(self, obs):
        key = next(self.order, None)
        return "stop" if key is None else f"play {key}"


class Sense:
    """Tap each key, then sort by sustained force or the strongest audible mode."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.values = []
        self.play = None
        self.pending = False

    def act(self, obs):
        if obs.get("step") == 0:
            self.reset()
        if self.play is None:
            if "touch" not in obs and "audio" not in obs:
                self.play = iter(range(6))
            else:
                if self.pending:
                    if "touch" in obs:
                        self.values.append(float(np.mean(obs["touch"][200:240])))
                    else:
                        spectrum = np.abs(np.fft.rfft(obs["audio"]))
                        self.values.append(int(np.argmax(spectrum)))
                if len(self.values) < 6:
                    self.pending = True
                    return f"tap {len(self.values)}"
                self.play = iter(sorted(range(6), key=self.values.__getitem__))
        key = next(self.play, None)
        return "stop" if key is None else f"play {key}"
