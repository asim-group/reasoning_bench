"""Read-only, real-time MuJoCo views for interactive local evaluations."""

import time

import glfw
import mujoco as mj
import numpy as np

from .meshes import ARM_GROUP
from .protocol import BALANCE, FOUR_MARBLES, TASK, TASKS, TRAY_TASKS
from .workbench import prepare_overview


def _label(value, limit=30):
    """Keep arbitrary policy names out of the overlay's control characters."""
    return "".join(c if " " <= c <= "~" else "?" for c in value[:limit])


def _camera(model, name):
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = model.camera(name).id
    return camera


def _telemetry(task, trial):
    """Spectator readout. Never appended to policy observations or recorded RGB."""
    if task in TRAY_TASKS:
        roll, pitch = np.degrees(trial.proprio()[3:5])
        speeds = np.atleast_1d(np.linalg.norm(trial.velocity, axis=-1)) * 1000
        speed = "   ".join(f"{v:.1f}" for v in speeds)
        return f"Roll {roll:+.2f} deg    Pitch {pitch:+.2f} deg", f"Speed on tray   {speed} mm/s"
    if task == BALANCE:
        left, right = trial.pad_forces()
        gap = trial.proprio()[-1] * 1000
        angle = trial.displayed_angle
        window = trial.stop_window
        stop_l, stop_r = (
            np.mean(window, axis=0) if len(window) == window.maxlen else trial.stop_forces()
        )
        label = "40 ms mean" if len(window) == window.maxlen else "current"
        return (
            f"Needle {angle:+.2f} deg    Stops L/R ({label}) {stop_l:.2f} / {stop_r:.2f} N",
            f"Gap {gap:.1f} mm    Pad forces {left:.1f} / {right:.1f} N",
        )
    if task not in TASKS:
        x, y, z = trial.arm.tip(trial.data) * 1000
        return (
            f"Tool XYZ   {x:.0f}   {y:.0f}   {z:.0f} mm",
            f"Gap {trial.data.qpos[-2:].sum() * 1000:.1f} mm   Contact {trial.force:.1f} N",
        )


class LiveViewer:
    """One desktop window per run. Each episode has its own model and GL resources."""

    def __init__(self, manifest):
        self.task = manifest["task"]
        self.lab_cases = None
        if manifest.get("protocol") == "lab-v1":
            self.lab_cases = enumerate(manifest["case_ids"], 1)
            self.title = manifest["title"]
        else:
            self.title = TASKS[self.task].title
        if manifest.get("maze") in ("precision", "runoff", "turnstile", "escapement"):
            self.title += f" ({manifest['maze']})"
        if manifest.get("track") == "servo":
            self.title += " (joint servo)"
        if manifest.get("start_at_gate"):
            self.title += " (gate continuation)"
        if "maze" in manifest and manifest.get("camera_only"):
            self.title += " (camera-only)"
            if "lighting" in manifest:
                self.title += f" ({manifest['lighting']} lighting)"
        if "level" in manifest:
            mode = (
                manifest["interface"]
                if self.lab_cases
                else ("camera-only" if manifest["camera_only"] else "numeric needle")
            )
            self.title += f" (level {manifest['level']}, {mode})"
        self.total = len(manifest["case_ids"])
        self.budget = manifest["budget"]
        self.solved = 0
        self.paused = False
        self.context = None
        self.options = mj.MjvOption()
        self.top_options = mj.MjvOption()
        self.perspective = manifest.get("camera") in ("perspective", "inspection", "skylight")
        self.top_options.geomgroup[ARM_GROUP] = int(self.perspective)
        robot = manifest["robot"].upper()
        if robot == "URDF":
            arm = manifest["arm"]
            count = len(arm["home"])
            model = arm.get("native", "URDF").upper()
            robot = f"{model} {count} joints"
            if self.task in TRAY_TASKS:
                robot = f"{model} 2x{count} {arm.get('pairing', 'mirrored')}"
                if arm.get("passive_pitch"):
                    robot += " + passive pitch"
        policy = _label(manifest["policy"])
        self.heading = f"{self.title}    /    {robot}    /    {policy}"
        if not glfw.init():
            raise RuntimeError("--live needs a desktop display with OpenGL. Check your display.")
        # MuJoCo's offscreen renderer leaves the GLFW visibility hint disabled.
        glfw.default_window_hints()
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        glfw.window_hint(glfw.SAMPLES, 4)
        width, height = (960, 640) if self.task == TASK else (1120, 560)
        bars = 2 if self.task == TASK else 3
        self.window = glfw.create_window(width, height + 44 * bars, "Reasoning Bench", None, None)
        glfw.default_window_hints()
        if not self.window:
            raise RuntimeError("Could not open the live window. Check desktop OpenGL support.")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        glfw.set_key_callback(self.window, self._key)

    def _key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(window, True)

    def begin(self, case_id, index, trial):
        if self.window is None:
            return
        if self.lab_cases:
            index, case_id = next(self.lab_cases)
            self.budget = trial.budget
        self.trial = trial
        glfw.make_context_current(self.window)
        self.case = f"Episode {index}/{self.total}    {case_id}"
        self.step = 0
        self.command = "Ready"
        self.result = ""
        self.scene = mj.MjvScene(trial.model, maxgeom=2000)
        self.camera = _camera(trial.model, "arm" if trial.drive else "detail")
        self.overhead = _camera(trial.model, "top")
        scale = glfw.get_framebuffer_size(self.window)[0] / max(
            1, glfw.get_window_size(self.window)[0]
        )
        self.context = mj.MjrContext(trial.model, 250 if scale > 1.5 else 150)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW, self.context)
        self.last = trial.data.time
        self.deadline = time.monotonic()
        self.frame(trial)

    def waiting(self):
        """Pump window events without blocking the worker deadline or stepping physics."""
        if self.window is None:
            return
        glfw.poll_events()
        if glfw.window_should_close(self.window):
            self.close()
        else:
            self._draw(self.trial, command="Waiting for policy")

    def action(self, step, action):
        if self.window is not None and self.paused:
            self._wait(self.trial, time.monotonic())
        self.step = step
        if isinstance(action, str):
            self.command = _label(action)
        elif isinstance(action, (list, tuple, np.ndarray)):
            try:
                self.command = "  ".join(f"{float(x):+.2f}" for x in action[:5])
            except (TypeError, ValueError, OverflowError):
                self.command = "Invalid action"
        else:
            self.command = "Action"

    def _render(self, trial, camera, options, rect):
        mj.mjv_updateScene(
            trial.model, trial.data, options, None, camera, mj.mjtCatBit.mjCAT_ALL, self.scene
        )
        if camera is self.camera and trial.drive:
            prepare_overview(self.scene, trial.data, trial.drive)
        elif self.perspective and camera is self.overhead:
            from marble_maze.optics import matte_arms

            matte_arms(trial.model, self.scene)
        mj.mjr_render(rect, self.scene, self.context)

    def _draw(self, trial, *, command=None):
        # The policy may have just rendered RGB in a different GL context.
        glfw.make_context_current(self.window)
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        bar = round(44 * height / max(1, glfw.get_window_size(self.window)[1]))
        panel = _telemetry(self.task, trial)
        available = max(1, height - (3 if panel else 2) * bar)
        rect = mj.MjrRect
        mj.mjr_rectangle(rect(0, 0, width, height), 0.045, 0.073, 0.098, 1)
        if self.task == TASK:
            h = max(1, min(available // 2, width // 3))
            x, y = (width - 3 * h) // 2, height // 2
            views = rect(x, y, 3 * h, h), rect(x, y - h, 3 * h, h)
        else:
            size = max(1, min(available, width // 2))
            x, y = width // 2, (height - size + bar) // 2
            views = rect(x - size, y, size, size), rect(x, y, size, size)
        self._render(trial, self.camera, self.options, views[0])
        self._render(trial, self.overhead, self.top_options, views[1])

        def labels(y, left, right):
            panel = rect(0, y, width, bar)
            for pos, text in (
                (mj.mjtGridPos.mjGRID_LEFT, left),
                (mj.mjtGridPos.mjGRID_RIGHT, right),
            ):
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, pos, panel, text, "", self.context)

        if panel:
            labels(bar, *panel)
        state = "PAUSED" if self.paused or command else self.result or "LIVE"
        labels(height - bar, self.heading, f"{self.case}    /    {self.solved} solved")
        limit = f"/{self.budget}" if self.budget is not None else "    Untimed"
        metrics = f"{state}    {trial.data.time:.2f} s    Step {self.step}{limit}"
        if self.task == FOUR_MARBLES:
            metrics += f"    {sum(trial.occupied())}/4 seated"
        close_key = "hide" if self.budget is not None else "stop"
        labels(
            0,
            f"{metrics}    {command or self.command}",
            f"Space  pause / resume      Esc  {close_key}",
        )
        glfw.swap_buffers(self.window)

    def _wait(self, trial, deadline):
        glfw.poll_events()
        while True:
            if glfw.window_should_close(self.window):
                self.close()
                return
            if self.paused:
                self._draw(trial)
                glfw.wait_events_timeout(0.1)
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            glfw.wait_events_timeout(remaining)

    def frame(self, trial):
        if self.window is None:
            return
        # Run at 1x when possible. Never fast-forward after a slow inference or pause.
        self.deadline += trial.data.time - self.last
        self.last = trial.data.time
        self._wait(trial, self.deadline)
        if self.window is not None:
            self.deadline = max(self.deadline, time.monotonic() - 0.005)
            self._draw(trial)

    def end(self, trial, row):
        if self.window is None:
            return
        self.solved += int(row["success"])
        self.result = row["reason"].replace("_", " ").upper()
        self.frame(trial)
        if self.window is not None:
            self._wait(trial, time.monotonic() + 0.8)
            self._release()

    def _release(self):
        self.trial = None
        if self.context is not None:
            glfw.make_context_current(self.window)
            self.context.free()
            self.context = None

    def close(self):
        if self.window is not None:
            self._release()
            glfw.destroy_window(self.window)
            self.window = None
