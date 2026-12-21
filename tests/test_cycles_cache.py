"""Opt-in sharing of exact initial observations for paired Cycles trials."""

import os
import sys
import unittest
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from marble_maze import cycles
from marble_maze.layout import pair
from marble_maze.servo import ServoTrial
from PIL import Image

from reasoning_bench.protocol import MARBLE
from reasoning_bench.robots import select_robot
from tools.check_servo_camera import lift


@contextmanager
def fake_renderer():
    """Give each exposure a distinct color to make unintended reuse visible."""
    renders = []

    def start(*args, cwd, **kwargs):
        worker = Mock()

        def render():
            renders.append(len(renders) + 1)
            Image.new("RGB", (640, 640), (renders[-1], 19, 201)).save(Path(cwd) / "ready.png")

        worker.stdin.flush.side_effect = render
        return worker

    with (
        patch.object(cycles.shutil, "which", return_value=sys.executable),
        patch.object(cycles.subprocess, "Popen", side_effect=start),
        patch.object(cycles, "scene_data", return_value={"scene": 0}) as scene,
    ):
        yield renders, scene


def fresh(trial):
    with closing(cycles.CyclesCamera(trial)) as camera:
        return camera.image()


class CyclesCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task=MARBLE)
        cls.layout = pair(0, maze="runoff")[0]

    def trial(self, ball="solid"):
        return closing(
            ServoTrial(
                self.layout, arm=self.arm, camera="perspective", renderer="cycles", ball=ball
            )
        )

    def test_reset_only_and_mutable_rgb_isolation(self):
        with fake_renderer() as (renders, _), cycles.exposure_cache() as stats:
            with self.trial() as solid:
                first = solid.image()
                first[:] = 0
            with self.trial("shell") as shell:
                hit = shell.image()
                self.assertEqual(hit.dtype, np.uint8)
                self.assertEqual(hit.shape, (640, 640, 3))
                self.assertIsNone(shell.cycles.process)
                self.assertEqual(hit[0, 0].tolist(), [1, 19, 201])
                hit[:] = 0
                self.assertEqual(fresh(shell)[0, 0].tolist(), [1, 19, 201])
                lift(shell)
                self.assertEqual(shell.image()[0, 0, 0], 2)
                self.assertEqual(fresh(shell)[0, 0, 0], 3)
            self.assertEqual(renders, [1, 2, 3])
            self.assertEqual(stats, {"hits": 2, "misses": 1})

    def test_bypass_and_independent_runs(self):
        with self.trial() as trial, fake_renderer():
            self.assertEqual(fresh(trial)[0, 0, 0], 1)
            self.assertEqual(fresh(trial)[0, 0, 0], 2)
            with cycles.exposure_cache() as stats:
                self.assertEqual(fresh(trial)[0, 0, 0], 3)
                with cycles.exposure_cache(enabled=False) as bypass:
                    self.assertEqual(fresh(trial)[0, 0, 0], 4)
                self.assertEqual(bypass, {"hits": 0, "misses": 0})
                self.assertEqual(fresh(trial)[0, 0, 0], 3)
            self.assertEqual(stats, {"hits": 1, "misses": 1})
            with cycles.exposure_cache():
                self.assertEqual(fresh(trial)[0, 0, 0], 5)

    def test_exact_scene_pose_and_lru_bound(self):
        with self.trial() as trial, fake_renderer() as (_, scene), cycles.exposure_cache():
            self.assertEqual(fresh(trial)[0, 0, 0], 1)
            packet = cycles.pose(trial)
            packet["tray_position"][0] += 1e-14
            with patch.object(cycles, "pose", return_value=packet):
                self.assertEqual(fresh(trial)[0, 0, 0], 2)
            self.assertEqual(fresh(trial)[0, 0, 0], 1)
            for i in range(1, cycles._RESET_LIMIT + 1):
                scene.return_value = {"scene": i}
                self.assertEqual(fresh(trial)[0, 0, 0], i + 2)
            scene.return_value = {"scene": 0}
            self.assertEqual(fresh(trial)[0, 0, 0], cycles._RESET_LIMIT + 3)

    @unittest.skipUnless(os.environ.get("BENCH_CYCLES") == "1", "requires Blender")
    def test_actual_solid_shell_pair_and_independent_motion(self):
        with cycles.exposure_cache() as stats:
            with self.trial() as solid:
                original = solid.image()
                self.assertIsNotNone(solid.cycles.process)
            with self.trial("shell") as shell:
                np.testing.assert_array_equal(original, shell.image())
                self.assertIsNone(shell.cycles.process)
                lift(shell)
                self.assertFalse(np.array_equal(original, shell.image()))
                self.assertIsNotNone(shell.cycles.process)
            self.assertEqual(stats, {"hits": 1, "misses": 1})
