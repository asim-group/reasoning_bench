"""Escapement's off-axis soft source keeps the inspection camera calibration."""

import json
import os
import tempfile
import unittest
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from marble_maze import inspection, skylight
from marble_maze.layout import pair
from marble_maze.servo import ServoTrial
from PIL import Image

from examples.servo_marble import pickup
from examples.turnstile_marble import Policy, violet
from reasoning_bench.protocol import MARBLE
from reasoning_bench.robots import select_robot
from tools import compare_skylight


def integration(trial):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    data = np.empty(mj.mj_stateSize(trial.model, spec))
    mj.mj_getState(trial.model, trial.data, data, spec)
    return data


class SkylightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task=MARBLE)
        cls.boards = pair(0, maze="escapement")

    def trial(self, board, camera="skylight", **kwargs):
        return closing(ServoTrial(board, arm=self.arm, camera=camera, **kwargs))

    def test_source_geometry_and_legacy_sampling(self):
        points = -800 * skylight._RAYS
        self.assertEqual(points.shape, (24, 3))
        np.testing.assert_allclose(points.mean(axis=0), [-28, 154.4, 800])
        uv = (points[:, :2] - [-28, 154.4]) / [88, 80]
        self.assertTrue(np.all(np.linalg.norm(uv, axis=1) < 1))
        np.testing.assert_allclose(uv[:12], -uv[12:])
        self.assertEqual(inspection._RAYS.shape, (16, 3))
        np.testing.assert_allclose(inspection._RAYS.mean(axis=0), [0.114, 0.042, -1.0])

    def test_same_camera_and_dynamics(self):
        board = self.boards[0]
        for union in (False, True):
            with (
                self.trial(board, union_deck=union, wrist_sensors=True) as t,
                self.trial(board, "inspection", union_deck=union, wrist_sensors=True) as old,
            ):
                self.assertEqual(t.scene_hash, old.scene_hash)
                self.assertEqual((t.cameras.width, t.cameras.height), (960, 960))
                self.assertEqual(t.model.camera("top").fovy[0], 32.5)
                np.testing.assert_array_equal(t.data.cam_xpos, old.data.cam_xpos)
                np.testing.assert_array_equal(t.data.cam_xmat, old.data.cam_xmat)
                for k in range(29):
                    action = [1, 1, *(pickup(k) - t.data.ctrl)]
                    t.step(action)
                    old.step(action)
                self.assertTrue(t.lifted)
                np.testing.assert_array_equal(integration(t), integration(old))
                np.testing.assert_array_equal(t.wrenches, old.wrenches)

    def test_rejects_incompatible_options(self):
        for maze, config in (
            ("turnstile", {}),
            ("runoff", {}),
            ("escapement", {"occlusion": "simple"}),
            ("escapement", {"lighting": "panel"}),
            ("escapement", {"renderer": "cycles"}),
        ):
            with (
                self.subTest(maze=maze, config=config),
                self.assertRaisesRegex(ValueError, "Skylight"),
            ):
                self.trial(pair(0, maze=maze)[0], **config)

    def test_restore_after_failed_exposure(self):
        lamp = SimpleNamespace(
            castshadow=True, dir=np.array([0.0, 0.0, -1.0]), pos=np.array([0.0, 0.0, 0.8])
        )
        direction, position = lamp.dir.copy(), lamp.pos.copy()
        renderer = Mock(scene=SimpleNamespace(lights=[lamp], nlight=1))
        renderer.render.side_effect = RuntimeError("interrupted")
        with (
            self.trial(self.boards[0]) as t,
            patch.object(t.cameras, "top_scene", return_value=renderer),
            patch.object(inspection, "matte_arms"),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            t.image()
        np.testing.assert_array_equal(lamp.dir, direction)
        np.testing.assert_array_equal(lamp.pos, position)

    def test_compare_reset_frame_and_reject_changed_archive(self):
        case = SimpleNamespace(layout=self.boards[0], id="me-0000-A")
        with self.trial(case.layout) as t:
            row = {"scene_sha256": t.scene_hash, "actions": []}
        meta = {
            "maze": "escapement",
            "track": "servo",
            "camera": "inspection",
            "robot": "urdf",
            "arm": self.arm,
        }
        rgb = np.zeros((960, 960, 3), dtype=np.uint8)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(compare_skylight, "read_run", return_value=(meta, [row], [case])),
            patch.object(ServoTrial, "image", return_value=rgb),
        ):
            run = Path(folder)
            (run / "frames").mkdir()
            png = run / "test.png"
            Image.fromarray(rgb).save(png)
            digest = sha256(png.read_bytes()).hexdigest()
            frame = png.rename(run / "frames" / f"{digest}.png")
            decision = {
                "episode": case.id,
                "step": 0,
                "request": {"image_times_ms": [0]},
                "image_sha256": [digest],
            }
            (run / "decisions.jsonl").write_text(json.dumps(decision) + "\n")
            report = compare_skylight.compare(run, [0])
            exposure = report["episodes"][case.id][0]
            self.assertEqual(exposure["inspection"]["archive_changed_pixels"], 0)
            self.assertEqual(
                exposure["inspection"]["rgb_sha256"], exposure["skylight"]["rgb_sha256"]
            )
            frame.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed archive PNG"):
                compare_skylight.compare(run)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_distinct_illumination_and_matching_lift_images(self):
        images = []
        for board, camera in (
            (self.boards[0], "skylight"),
            (self.boards[1], "skylight"),
            (self.boards[0], "inspection"),
        ):
            with self.trial(board, camera, union_deck=True) as t:
                for k in range(29):
                    t.step([1, 1, *(pickup(k) - t.data.ctrl)])
                before = integration(t)
                t.capture()
                t.capture()
                self.assertEqual(len(t.exposures), 1)
                _, rgb = t.exposures[0]
                self.assertEqual(rgb.shape, (960, 960, 3))
                self.assertEqual(rgb.dtype, np.uint8)
                self.assertGreater(violet(rgb).sum(), 100)
                self.assertTrue(Policy().plan(rgb))
                if not images:
                    self.assertEqual(t.video_frame().shape, (640, 1280, 3))
                np.testing.assert_array_equal(integration(t), before)
                images.append(rgb)
        np.testing.assert_array_equal(images[0], images[1])
        self.assertTrue(np.any(images[0] != images[2]))


if __name__ == "__main__":
    unittest.main()
