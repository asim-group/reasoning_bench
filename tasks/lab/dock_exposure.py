"""Historical, render-only Pendulum Dock poses from the actual integration ticks."""

from collections import deque
from copy import copy
from types import SimpleNamespace

import mujoco as mj

INTERVAL_MS = 40


class DockExposure:
    """Keep 40 ms of joint positions plus one tick for MuJoCo's display lag."""

    def __init__(self, trial):
        self._model = trial.model
        self._lag = round(INTERVAL_MS / (1000 * trial.dt))
        self._poses = deque(maxlen=self._lag + 2)
        # At exactly 40 ms, the requested image is reset, whose pre-step
        # pose belongs to the initial settling phase before this recorder.
        self._reset = copy(trial.data)
        self.sample(trial)

    def sample(self, trial):
        """Call once after each mj_step, including the settling interval."""
        poses = self._poses
        if trial.model is not self._model or (poses and trial.ticks != poses[-1][0] + 1):
            raise ValueError("Dock exposures require consecutive ticks of one trial")
        d = trial.data
        poses.append((trial.ticks, trial.used, d.time, d.qpos.copy()))
        if len(poses) == poses.maxlen:
            self._reset = None

    def earlier(self, trial, renderer="mujoco"):
        """Return a detached image source, or None before 40 ms of history."""
        if renderer not in ("mujoco", "cycles"):
            raise ValueError("Choose mujoco or cycles for the dock camera")
        poses = self._poses
        if trial.model is not self._model or trial.ticks != poses[-1][0]:
            raise ValueError("Dock exposure history is not current")
        if len(poses) <= self._lag:
            return None
        ticks, used, time, qpos = poses[-self._lag - 1]
        if renderer == "mujoco" and self._reset is not None:
            data = copy(self._reset)
        else:
            data = mj.MjData(self._model)
            data.time = time
            # mj_step leaves the visible transforms at the beginning of
            # the tick. Cycles instead forwards the integrated qpos.
            data.qpos[:] = poses[0][3] if renderer == "mujoco" else qpos
            mj.mj_fwdKinematics(self._model, data)
            data.qpos[:] = qpos
        return SimpleNamespace(
            model=self._model, design=trial.design, data=data, ticks=ticks, used=used
        )
