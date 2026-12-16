"""Read-only, real-time MuJoCo views for interactive local evaluations."""

import time

import glfw
import mujoco as mj
import numpy as np

from .meshes import ARM_GROUP
from .protocol import BLIND, MARBLE, TASK, TASKS
from .workbench import prepare_overview


def _label(value, limit=30):
    """Keep arbitrary policy names out of the overlay's control characters."""
    return "".join(c if " " <= c <= "~" else "?" for c in value[:limit])


def _camera(model, name):
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = model.camera(name).id
    return camera


class LiveViewer:
    """One desktop window per run. Each episode has its own model and GL resources."""

    speaker = None

    def __init__(self, manifest):
        self.task = manifest["task"]
        self.title = TASKS[self.task].title
        if manifest.get("maze") == "precision":
            self.title += " (precision)"
        self.total = len(manifest["case_ids"])
        self.budget = manifest["budget"]
        self.solved = 0
        self.paused = False
        self.context = None
        self.options = mj.MjvOption()
        self.top_options = mj.MjvOption()
        self.top_options.geomgroup[ARM_GROUP] = 0
        robot = manifest["robot"].upper()
        if robot == "URDF":
            arm = manifest["arm"]
            count = len(arm["home"])
            model = arm.get("native", "URDF").upper()
            robot = f"{model} {count} joints"
            if self.task == MARBLE:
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
        self.window = glfw.create_window(width, height + 88, "Reasoning Bench", None, None)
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

    def enable_audio(self):
        from .live_audio import KeySpeaker

        self.speaker = KeySpeaker()

    def after_press(self, trial):
        if self.speaker is None:
            return
        # A failed or interrupted stroke can leave the previous reading latched.
        if trial.reason not in ("", "success", "wrong_key", "action_budget"):
            return
        samples = trial.readings().get("audio")
        if samples:
            self.speaker.play(samples)

    def _render(self, trial, camera, options, rect):
        mj.mjv_updateScene(
            trial.model, trial.data, options, None, camera, mj.mjtCatBit.mjCAT_ALL, self.scene
        )
        if camera is self.camera and trial.drive:
            prepare_overview(self.scene, trial.data, trial.drive)
        mj.mjr_render(rect, self.scene, self.context)

    def _draw(self, trial, *, command=None):
        # The policy may have just rendered RGB in a different GL context.
        glfw.make_context_current(self.window)
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        if self.task == BLIND:
            from blind_keys.scene import highlight

            highlight(trial.model, trial.data)
        bar = round(44 * height / max(1, glfw.get_window_size(self.window)[1]))
        available = max(1, height - 2 * bar)
        rect = mj.MjrRect
        mj.mjr_rectangle(rect(0, 0, width, height), 0.045, 0.073, 0.098, 1)
        if self.task == TASK:
            h = max(1, min(available // 2, width // 3))
            x, y = (width - 3 * h) // 2, height // 2
            views = rect(x, y, 3 * h, h), rect(x, y - h, 3 * h, h)
        else:
            size = max(1, min(available, width // 2))
            x, y = width // 2, (height - size) // 2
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

        state = "PAUSED" if self.paused else self.result or "LIVE"
        labels(height - bar, self.heading, f"{self.case}    /    {self.solved} solved")
        limit = f"/{self.budget}" if self.budget is not None else "    Untimed"
        metrics = f"{state}    {trial.data.time:.2f} s    Step {self.step}{limit}"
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
        if self.speaker is not None:
            self.speaker.close()
            self.speaker = None
        if self.window is not None:
            self._release()
            glfw.destroy_window(self.window)
            self.window = None
