"""Escapement's calibrated inspection sensor and equal-history controls."""

import os
import unittest
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from marble_maze import inspection
from marble_maze.layout import pair
from marble_maze.servo import ServoTrial

from examples.servo_marble import pickup
from examples.turnstile_marble import Policy, violet
from reasoning_bench.protocol import MARBLE
from reasoning_bench.robots import select_robot


def state(trial):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mj.mj_stateSize(trial.model, spec))
    mj.mj_getState(trial.model, trial.data, values, spec)
    return values


class InspectionCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task=MARBLE)
        cls.boards = pair(0, maze="escapement")

    def trial(self, board, camera="inspection", **kwargs):
        return closing(ServoTrial(board, arm=self.arm, camera=camera, **kwargs))

    def test_change_in_projection_preserves_trajectory(self):
        board = self.boards[0]
        with self.trial(board) as t, self.trial(board, "perspective") as prior:
            self.assertEqual(t.scene_hash, prior.scene_hash)
            self.assertEqual((t.cameras.width, t.cameras.height), (960, 960))
            self.assertEqual((prior.cameras.width, prior.cameras.height), (640, 640))
            self.assertEqual(t.model.camera("top").fovy[0], 32.5)
            cam = t.data.camera("top")
            np.testing.assert_array_equal(cam.xpos, [0, -0.105, 0.791])
            np.testing.assert_array_equal(prior.data.camera("top").xpos, [0, -0.265, 0.75])
            direction = [0, 0.004, 0.03] - cam.xpos
            np.testing.assert_allclose(
                -cam.xmat.reshape(3, 3)[:, 2], direction / np.linalg.norm(direction)
            )
            for k in range(29):
                move = [1, 1, *(pickup(k) - t.data.ctrl)]
                t.step(move)
                prior.step(move)
            self.assertTrue(t.lifted)
            np.testing.assert_array_equal(state(t), state(prior))

    def test_no_incompatible_combinations(self):
        for maze, config in (
            ("turnstile", {}),
            ("runoff", {}),
            ("escapement", {"occlusion": "simple"}),
            ("escapement", {"lighting": "panel"}),
            ("escapement", {"renderer": "cycles"}),
        ):
            with self.subTest(maze=maze, config=config), self.assertRaises(ValueError):
                self.trial(pair(0, maze=maze)[0], **config)

    def test_lighting_restored_on_render_error(self):
        sun = SimpleNamespace(
            castshadow=True, dir=np.array([0.0, 0.0, -1.0]), pos=np.array([0.0, 0.0, 0.8])
        )
        direction, position = sun.dir.copy(), sun.pos.copy()
        renderer = Mock(scene=SimpleNamespace(lights=[sun], nlight=1))
        renderer.render.side_effect = RuntimeError("test")
        t = Mock()
        t.cameras.top_scene.return_value = renderer
        with patch.object(inspection, "matte_arms"), self.assertRaisesRegex(RuntimeError, "test"):
            inspection.image(t)
        np.testing.assert_array_equal(sun.dir, direction)
        np.testing.assert_array_equal(sun.pos, position)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_lift_exposure_identical_before_contact(self):
        for i, board in enumerate(self.boards):
            with self.trial(board) as t:
                for k in range(29):
                    t.step([1, 1, *(pickup(k) - t.data.ctrl)])
                before = state(t)
                rgb = t.image()
                np.testing.assert_array_equal(before, state(t))
                self.assertEqual(rgb.shape, (960, 960, 3))
                self.assertEqual(rgb.dtype, np.uint8)
                self.assertGreater(violet(rgb).sum(), 100)
                self.assertTrue(Policy().plan(rgb))
                if i == 0:
                    first = rgb
                else:
                    np.testing.assert_array_equal(first, rgb)
