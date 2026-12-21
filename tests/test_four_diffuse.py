"""Sensor-level guarantees for the opt-in soft-light Four Marbles view."""

import os
import unittest
from contextlib import closing
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from four_marbles import diffuse, layout, stagger
from four_marbles.servo import FourServoTrial

from reasoning_bench.robots import select_robot
from tools.check_four_diffuse import compare
from tools.check_four_inertia import commands
from tools.compare_four_optics import state


class FourDiffuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task="four-marbles")

    def trial(self, board, camera="diffuse"):
        return closing(
            FourServoTrial(
                board,
                arm=self.arm,
                camera=camera,
                wrist_sensors=True,
                union_deck=True,
                pattern="diagonal",
            )
        )

    def test_same_camera_and_physical_history(self):
        for board in (layout.pair(2)[0], stagger.pair(0)[0]):
            with self.trial(board, "skylight") as old, self.trial(board) as new:
                self.assertEqual(new.scene_hash, old.scene_hash)
                for key in ("cam_projection", "cam_fovy", "cam_pos", "cam_quat"):
                    np.testing.assert_array_equal(getattr(old.model, key), getattr(new.model, key))
                for action in commands():
                    old.step(action)
                    new.step(action)
                    self.assertEqual(state(old), state(new))
                self.assertTrue(new.lifted)
                self.assertEqual(old.result(), new.result())

    def test_footprint_has_no_phase_shift_or_channel_cross_talk(self):
        frame = np.zeros((7, 9, 3), np.uint8)
        frame[2, 4, 0] = 216
        image = diffuse._footprint(frame)
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.shape, frame.shape)
        self.assertEqual(int(image.sum()), 216)
        expected = 6 * np.outer([1, 4, 1], [1, 4, 1])
        np.testing.assert_array_equal(image[1:4, 3:6, 0], expected)
        frame[:] = 255
        np.testing.assert_array_equal(diffuse._footprint(frame), frame)

    def test_render_copy_only_and_restoration_after_failure(self):
        with self.trial(layout.pair(2)[0]) as t:
            for action in commands()[:4]:
                t.step(action)
            m, d = t.model, t.data
            scene = mj.MjvScene(m, maxgeom=1000)
            camera = mj.MjvCamera()
            camera.type = mj.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = m.camera("top").id
            mj.mjv_updateScene(m, d, t.cameras.options, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
            balls = diffuse._balls(m, scene)
            matrices = np.stack([g.mat for g in balls])
            self.assertGreater(float(np.max(np.abs(matrices - np.eye(3)))), 0.01)
            positions = np.stack([g.pos for g in balls])
            actual = d.geom_xmat.copy()
            before = state(t)
            renderer = Mock(scene=scene, height=2, width=2)

            def interrupted():
                for geom in balls:
                    np.testing.assert_array_equal(geom.mat, np.eye(3))
                np.testing.assert_array_equal([g.pos for g in balls], positions)
                np.testing.assert_array_equal(d.geom_xmat, actual)
                raise RuntimeError("interrupted")

            renderer.render.side_effect = interrupted
            with (
                patch.object(t.cameras, "top_scene", return_value=renderer),
                self.assertRaisesRegex(RuntimeError, "interrupted"),
            ):
                t.image()
            np.testing.assert_array_equal([g.mat for g in balls], matrices)
            np.testing.assert_array_equal(d.geom_xmat, actual)
            self.assertEqual(state(t), before)
            m.material("enamel").texid[1] = 0
            with self.assertRaisesRegex(ValueError, "untextured"):
                diffuse._balls(m, scene)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_spin_alone_is_invisible_and_translation_remains_visible(self):
        poses = compare(stagger.pair(0)[0], "stagger", cameras=("diffuse",))["diffuse"]
        self.assertEqual(poses[0]["twins"]["pixels"], 0)
        for pose in poses[1:]:
            self.assertEqual(pose["spin_only"]["pixels"], 0)
            self.assertLess(pose["max_fit_error_mm"], 0.52)
        self.assertGreater(poses[-1]["true_shift_px"], 2.5)
        self.assertGreater(poses[-1]["centres_only"]["over_8"], 100)
        self.assertGreater(poses[-1]["fit_shift_px"], 2.5)
