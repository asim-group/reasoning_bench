"""Public images and replay metadata of the fixed perspective SO-101 camera."""

import json
import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.layout import pair
from marble_maze.servo import ServoTrial

from examples.servo_marble import pickup
from reasoning_bench.meshes import ARM_GROUP
from reasoning_bench.protocol import MARBLE
from reasoning_bench.replay import replay
from reasoning_bench.report import read_run
from reasoning_bench.robots import select_robot
from reasoning_bench.runner import run
from tests.test_agent import call
from tools.check_marble_agent import audit


class ServoCameraTests(unittest.TestCase):
    def test_change_in_projection_preserves_trajectory(self):
        _, arm = select_robot("so101", task=MARBLE)
        layout = pair(0, maze="runoff")[0]
        with (
            closing(ServoTrial(layout, arm=arm)) as a,
            closing(ServoTrial(layout, arm=arm, camera="perspective")) as b,
        ):
            self.assertEqual(a.scene_hash, b.scene_hash)
            index = b.model.camera("top").id
            self.assertEqual(b.model.cam_projection[index], mj.mjtProjection.mjPROJ_PERSPECTIVE)
            self.assertEqual(b.model.cam_fovy[index], 32.5)
            self.assertTrue(b.cameras.options.geomgroup[ARM_GROUP])
            self.assertFalse(a.cameras.options.geomgroup[ARM_GROUP])
            for i in range(29):
                move = [1, 1, *(pickup(i) - a.data.ctrl)]
                a.step(move)
                b.step(move)
                np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
                np.testing.assert_array_equal(a.data.qvel, b.data.qvel)
            self.assertTrue(b.lifted)
            self.assertEqual(a.result(), b.result())

    def test_camera_is_part_of_saved_condition(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ServoTrial, "image", return_value=np.zeros((8, 8, 3), dtype=np.uint8)),
            patch("reasoning_bench.providers.resolve") as resolve,
        ):
            root = Path(tmp)
            resolve.return_value.decide.side_effect = [call("stop")] * 2
            options = {
                "out": root,
                "task": MARBLE,
                "maze": "runoff",
                "ball": "paired",
                "policy": "agent",
                "model": "codex/test",
                "camera": "perspective",
                "camera_only": True,
                "progress": False,
            }
            with self.assertRaisesRegex(ValueError, "servo"):
                run(**options)
            result = run(track="servo", **options)
            self.assertEqual(result["camera"], "perspective")
            self.assertEqual(len(replay(root)), 2)
            self.assertEqual(audit(root)["calls"], 2)
            req = json.loads(resolve.return_value.decide.call_args_list[0].kwargs["prompt"])
            self.assertEqual(req["measurements"]["camera"], "perspective")
            self.assertIn("32.5", req["interface"])
            path = root / "run.json"
            record = json.loads(path.read_bytes())
            record.pop("camera")
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                read_run(root)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_panel_exposures_include_arms_without_inertia_label(self):
        _, arm = select_robot("so101", task=MARBLE)
        images = []
        for kind in ("solid", "shell"):
            with closing(
                ServoTrial(
                    pair(0, maze="runoff")[0],
                    arm=arm,
                    camera="perspective",
                    lighting="panel",
                    ball=kind,
                )
            ) as t:
                t.capture()
                frame = t.exposures[-1][1]
                self.assertEqual(frame.shape, (640, 640, 3))
                for edge in (frame[:, :100], frame[:, -100:]):
                    r, g, b = np.moveaxis(edge.astype(float), -1, 0)
                    self.assertGreater(np.sum((r > 160) & (g > 120) & (b < 100)), 1000)
                images.append(frame.astype(int))
                self.assertEqual(t.data.time, 0)
        self.assertLessEqual(np.max(abs(images[0] - images[1])), 1)
