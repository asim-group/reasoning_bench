"""Verify the dock history against poses recorded at the actual shutter time."""

import os
import unittest
from contextlib import closing
from copy import copy
from unittest.mock import patch

import mujoco as mj
import numpy as np
from lab import cameras, experiment, pendulum_dock
from lab.core import Trial
from lab.dock_exposure import DockExposure

from tests.test_pendulum_optics import probe, trial


class DockExposureTests(unittest.TestCase):
    def test_reset_boundary_at_both_timesteps(self):
        for dt in (0.001, 0.002):
            with closing(Trial(pendulum_dock.build("pendulum-dock", 64, 3), dt=dt)) as t:
                history = DockExposure(t)
                t.on_step = history.sample
                reset = t.ticks
                pose = t.data.geom_xpos.copy()
                snapshot = cameras.snapshot(t)
                self.assertIsNone(history.earlier(t))
                t._settle(0.040 - t.dt)
                self.assertIsNone(history.earlier(t, "cycles"))
                t._step()
                frame = history.earlier(t)
                self.assertEqual(frame.ticks, reset)
                np.testing.assert_array_equal(frame.data.geom_xpos, pose)
                self.assertEqual(cameras.snapshot(history.earlier(t, "cycles")), snapshot)

    def test_moving_pose_at_both_render_instants(self):
        with trial(65) as t:
            history = DockExposure(t)
            t.on_step = history.sample
            probe(t)
            self.assertFalse(t.error)
            captured = copy(t.data)
            forwarded = cameras.camera_data(t, forward=True)
            snapshot = cameras.snapshot(t)
            # The live MuJoCo transforms trail integrated qpos by one tick.
            self.assertFalse(np.array_equal(captured.geom_xpos, forwarded.geom_xpos))
            t._settle(0.040)
            live = copy(t.data)
            with (
                patch.object(mj, "mj_step", side_effect=AssertionError),
                patch.object(mj, "mj_forward", side_effect=AssertionError),
                patch.object(mj, "Renderer", side_effect=AssertionError),
            ):
                native = history.earlier(t)
                cycles = history.earlier(t, "cycles")
            for frame, expected in ((native, captured), (cycles, forwarded)):
                self.assertEqual((t.ticks - frame.ticks) * t.dt, 0.040)
                self.assertEqual(frame.data.time, captured.time)
                for field in ("qpos", "geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat"):
                    np.testing.assert_array_equal(
                        getattr(frame.data, field), getattr(expected, field)
                    )
            self.assertEqual(cameras.snapshot(cycles), snapshot)
            native.data.qpos[:] = 0
            np.testing.assert_array_equal(history.earlier(t).data.qpos, captured.qpos)
            np.testing.assert_array_equal(t.data.qpos, live.qpos)
            np.testing.assert_array_equal(t.data.qvel, live.qvel)
            self.assertEqual(t.data.time, live.time)

    def test_reject_stale_history(self):
        with trial(64) as t:
            history = DockExposure(t)
            t._settle(0.002)
            with self.assertRaises(ValueError):
                history.earlier(t)
            with self.assertRaises(ValueError):
                history.sample(t)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_exact_native_pixels(self):
        with trial(65) as t:
            history = DockExposure(t)
            t.on_step = history.sample
            probe(t)
            original = [experiment.picture(t, view) for view in t.design.cameras]
            t._settle(0.040)
            earlier = history.earlier(t)
            self.assertEqual(original, [experiment.picture(earlier, v) for v in t.design.cameras])
