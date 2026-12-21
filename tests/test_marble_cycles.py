"""Sensor fidelity, deterministic paired exposure and Blender worker lifetime."""

import os
import unittest
from collections import Counter
from contextlib import closing
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze import cycles
from marble_maze.cycles_worker import union
from marble_maze.layout import pair
from marble_maze.servo import ServoTrial
from PIL import Image

from examples.perspective_marble import Policy, Tracker
from examples.runoff_marble import separate
from reasoning_bench.protocol import MARBLE
from reasoning_bench.robots import select_robot
from tools.check_servo_camera import lift


def state(trial):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mj.mj_stateSize(trial.model, spec))
    mj.mj_getState(trial.model, trial.data, values, spec)
    return values


class MarbleCyclesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task=MARBLE)
        cls.layout = pair(0, maze="runoff")[0]

    def trial(self, *, camera="perspective", layout=None, **kw):
        return closing(ServoTrial(layout or self.layout, arm=self.arm, camera=camera, **kw))

    def test_require_uncovered_perspective_runoff(self):
        for config in (
            {"camera": None},
            {"layout": pair(0)[0]},
            {"layout": pair(0, maze="turnstile")[0]},
            {"lighting": "panel"},
            {"occlusion": "simple"},
            {"occlusion": "hard"},
        ):
            with (
                self.subTest(config=config),
                self.trial(**config) as t,
                self.assertRaisesRegex(ValueError, "uncovered Runoff"),
            ):
                cycles.CyclesCamera(t)

    def test_pose_packets_preserve_state_and_hide_inertia(self):
        with self.trial() as solid, self.trial(ball="shell") as shell:
            self.assertNotEqual(solid.scene_hash, shell.scene_hash)
            before = state(solid)
            p = cycles.pose(solid)
            self.assertEqual(p, cycles.pose(shell))
            self.assertEqual(set(p), {"transforms", "tray_position", "tray_rotation"})
            self.assertEqual(len(p["transforms"]), solid.model.ngeom)
            np.testing.assert_array_equal(before, state(solid))
            lift(solid)
            self.assertNotEqual(p, cycles.pose(solid))

    def test_grouped_surfaces_follow_tray_and_camera_stays_fixed(self):
        with self.trial() as t:
            # The worker joins these coplanar pieces in tray coordinates.
            # Skip loading dense arm meshes for this transform-only check.
            geoms = [{"name": t.model.geom(i).name} for i in range(t.model.ngeom)]
            with patch.object(cycles, "geometry", return_value=geoms):
                scene = cycles.scene_data(t)
            self.assertEqual(scene["top"]["fovy"], 32.5)
            np.testing.assert_allclose(scene["top"]["pos"], [0, -0.265, 0.75])
            grouped = [i for i, g in enumerate(scene["objects"]) if "local" in g]
            self.assertTrue(t.deck < set(grouped))
            lift(t)
            snapshot = cycles.pose(t)
            local = np.array([geoms[i]["local"] for i in grouped])
            world = local @ np.array(snapshot["tray_rotation"]).T + snapshot["tray_position"]
            np.testing.assert_allclose(world, t.data.geom_xpos[grouped], atol=1e-10)
            np.testing.assert_array_equal(scene["top"]["mat"], t.data.camera("top").xmat.ravel())
            np.testing.assert_array_equal(scene["top"]["pos"], t.data.camera("top").xpos)

    def test_box_union_retains_footprint_and_opening(self):
        # Four strips with overlaps create a 4 x 4 rim around a 2 x 2 hole.
        strips = [{"local": [0, y, 0], "size": [2, 0.5, 0.5]} for y in (-1.5, 1.5)] + [
            {"local": [x, 0, 0], "size": [0.5, 2, 0.5]} for x in (-1.5, 1.5)
        ]
        vertices, faces = union(strips)
        edges = Counter()
        top_area = 0
        for face in faces:
            for a, b in zip(face, face[1:] + face[:1], strict=True):
                edges[a, b] += 1
            points = np.array([vertices[i] for i in face])
            if np.all(points[:, 2] == 0.5):
                a, b, _, d = points
                top_area += np.cross(b - a, d - a)[2]
                self.assertGreaterEqual(abs(points.mean(axis=0)[:2]).max(), 1)
        self.assertEqual(top_area, 12)
        for (i, j), n in edges.items():
            self.assertEqual(n, 1)
            self.assertEqual(edges[j, i], 1)

    def test_worker_reuses_scene_and_returns_independent_rgb(self):
        with (
            self.trial() as trial,
            patch.object(cycles.shutil, "which", return_value="blender"),
            patch.object(cycles, "scene_data", return_value={}) as scene,
            patch.object(cycles.subprocess, "Popen") as start,
        ):
            with closing(cycles.CyclesCamera(trial)) as camera:
                worker = start.return_value

                def render():
                    Image.new("RGB", (640, 640), (11, 12, 13)).save(camera.output)

                worker.stdin.flush.side_effect = render
                first = camera.image()
                first[:] = 0
                self.assertEqual(camera.image()[0, 0].tolist(), [11, 12, 13])
                self.assertEqual(worker.stdin.write.call_count, 1)
                lift(trial)
                camera.image()
                self.assertEqual(worker.stdin.write.call_count, 2)
                scene.assert_called_once_with(trial)
                start.assert_called_once()
            camera.close()
            worker.stdin.close.assert_called_once()
            worker.wait.assert_called_once()
            self.assertFalse(camera.output.parent.exists())
            with self.assertRaisesRegex(RuntimeError, "closed"):
                camera.image()

    def test_missing_and_failed_blender_have_no_fallback(self):
        with self.trial() as trial:
            with (
                patch.object(cycles.shutil, "which", return_value=None),
                self.assertRaisesRegex(ValueError, "Blender"),
            ):
                cycles.CyclesCamera(trial).image()
            with (
                patch.object(cycles.shutil, "which", return_value="blender"),
                patch.object(cycles, "scene_data", return_value={}),
                patch.object(cycles.subprocess, "Popen") as start,
            ):
                start.return_value.poll.return_value = 1
                camera = cycles.CyclesCamera(trial)
                with self.assertRaisesRegex(RuntimeError, "Blender"):
                    camera.image()
                self.assertFalse(camera.output.parent.exists())
                start.return_value.wait.assert_called_once()

    @unittest.skipUnless(os.environ.get("BENCH_CYCLES") == "1", "requires Blender")
    def test_cycles_pair_and_lift(self):
        stats = self.enterContext(cycles.exposure_cache())
        with self.trial(renderer="cycles") as t:
            before = state(t)
            reset = t.image()
            np.testing.assert_array_equal(state(t), before)
            self.assertEqual(reset.shape, (640, 640, 3))
            self.assertEqual(reset.dtype, np.uint8)
            self.assertTrue(Policy().plan(reset))
            lift(t)
            before = state(t)
            rgb = t.image()
            self.assertFalse(np.array_equal(reset, rgb))
            np.testing.assert_array_equal(state(t), before)
            estimate = Tracker().observe(separate(rgb)[0], None)
            self.assertIsNotNone(estimate)
            self.assertLess(np.linalg.norm(t._local()[:2] - estimate), 0.003)
        self.assertTrue(t.cycles.closed)
        with self.trial(renderer="cycles", ball="shell") as t:
            np.testing.assert_array_equal(reset, t.image())
            self.assertEqual(stats, {"hits": 1, "misses": 1})
            # A cold CPU render can round a few channels differently. Keep
            # bitwise identity mandatory for the shared policy reset above.
            with (
                cycles.exposure_cache(enabled=False),
                self.trial(renderer="cycles", ball="shell") as cold,
            ):
                fresh = cold.image()
                self.assertIsNotNone(cold.cycles.process)
            delta = np.abs(reset.astype(np.int16) - fresh)
            self.assertLessEqual(delta.max(), 1)
            self.assertLess(np.count_nonzero(delta), reset.size * 0.0001)
            self.assertIsNone(t.cameras.top)
