"""Fixed calibration, physical parity and RGB registration on Four Marbles."""

import os
import unittest
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from four_marbles import optics
from four_marbles.layout import pair
from four_marbles.servo import FourServoTrial

from examples.servo_marble import CARRY, PITCH, ROLL, pickup
from reasoning_bench.meshes import ARM_GROUP
from reasoning_bench.robots import select_robot
from tools.compare_four_optics import compare, state


class FourOpticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task="four-marbles")
        cls.layout = pair(0)[0]

    def trial(self, camera="skylight", union=False):
        return closing(
            FourServoTrial(
                self.layout, arm=self.arm, camera=camera, wrist_sensors=True, union_deck=union
            )
        )

    def test_physical_state_and_original_orthographic_lens(self):
        for union in (False, True):
            with self.trial(None, union) as old, self.trial("skylight", union) as new:
                self.assertEqual(old.scene_hash, new.scene_hash)
                self.assertEqual(old.cameras.options.geomgroup[ARM_GROUP], 0)
                self.assertEqual(new.cameras.options.geomgroup[ARM_GROUP], 1)
                self.assertEqual((new.cameras.width, new.cameras.height), (640, 640))
                self.assertEqual(new.model.camera("top").fovy[0], 0.335)
                np.testing.assert_array_equal(new.model.cam_projection, old.model.cam_projection)
                np.testing.assert_array_equal(new.data.cam_xpos, old.data.cam_xpos)
                np.testing.assert_array_equal(new.data.cam_xmat, old.data.cam_xmat)
                for k in range(32):
                    action = [1, 1, *(pickup(k) - old.data.ctrl)]
                    old.step(action)
                    new.step(action)
                    self.assertEqual(state(old), state(new))
                self.assertTrue(new.lifted)
                self.assertEqual(new.result(), old.result())

    def test_render_samples_are_one_observation_and_restore_light(self):
        lamp = SimpleNamespace(
            castshadow=True, dir=np.array([0.0, 0.0, -1.0]), pos=np.array([0.0, 0.0, 0.8])
        )
        direction, position = lamp.dir.copy(), lamp.pos.copy()
        renderer = Mock(width=2, height=2, scene=SimpleNamespace(nlight=1, lights=[lamp]))
        renderer.render.return_value = np.full((2, 2, 3), 255, np.uint8)
        with (
            self.trial() as t,
            patch.object(t.cameras, "top_scene", return_value=renderer),
            patch.object(optics, "matte_arms"),
        ):
            before = state(t)
            t.capture()
            t.capture()
            self.assertEqual(len(t.exposures), 1)
            self.assertEqual(renderer.render.call_count, 16)
            np.testing.assert_array_equal(t.exposures[-1][1], renderer.render.return_value)
            self.assertEqual(state(t), before)
            t.step([1, 1, *(pickup(0) - t.data.ctrl)])
            t.capture()
            self.assertEqual([stamp for stamp, _ in t.exposures], [0, 50])
            renderer.render.side_effect = RuntimeError("interrupted")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                t.image()
        np.testing.assert_array_equal(lamp.dir, direction)
        np.testing.assert_array_equal(lamp.pos, position)

    def test_direct_sightlines_to_four_pockets_and_balls(self):
        # Trace from the orthographic lens plane, selecting only the arm meshes.
        with self.trial() as t:
            mask = np.zeros_like(t.cameras.options.geomgroup)
            mask[ARM_GROUP] = 1
            hit = np.empty(1, dtype=np.int32)
            angles = np.arange(16) * np.pi / 8
            ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
            offsets = np.vstack((np.zeros(3), 0.00865 * ring, 0.01285 * ring))
            for k in range(50):
                if k in (0, 9, 22, 32, 49):
                    d = t.data
                    camera = d.camera("top")
                    axis = -camera.xmat.reshape(3, 3)[:, 2]
                    for i, pocket in enumerate(self.layout.pockets):
                        seat = (offsets + [*pocket, 0]) @ d.xmat[t.board].reshape(3, 3).T
                        ball = d.geom(f"marble_{i}").xpos + ring * 0.006
                        for point in np.vstack((d.xpos[t.board] + seat, ball)):
                            length = (point - camera.xpos) @ axis
                            origin = point - length * axis
                            dist = mj.mj_ray(t.model, d, origin, axis, mask, True, -1, hit)
                            self.assertFalse(0 < dist < length)
                if k < 49:
                    q = (
                        pickup(k)
                        if k < 32
                        else (CARRY + min(1, (k - 31) / 12) * (0.033 * PITCH + 0.034 * ROLL))
                    )
                    t.step([1, 1, *(q - t.data.ctrl)])

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_matched_lift_seat_and_edge_images(self):
        views = compare(union_deck=True)["views"]
        self.assertEqual(set(views), {"reset", "pickup", "tilt", "seated", "rim"})
        for pair_images in views.values():
            old, new = pair_images["classic"], pair_images["skylight"]
            self.assertEqual(old["time_ms"], new["time_ms"])
            self.assertEqual(old["state_sha256"], new["state_sha256"])
            self.assertNotEqual(old["rgb_sha256"], new["rgb_sha256"])
        new = views["pickup"]["skylight"]
        self.assertGreater(min(new["ball_shadow_gray"]), 10)
        self.assertGreater(min(new["seat_facet_range_gray"]), 8)
        self.assertEqual(views["rim"]["skylight"]["occupied"], 0)
        self.assertEqual(views["seated"]["skylight"]["occupied"], 4)


if __name__ == "__main__":
    unittest.main()
