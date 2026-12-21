"""Concealed equal-mass shell assignments with matched camera and motor inputs."""

import os
import unittest
from contextlib import closing

import numpy as np
from four_marbles.inertia import SHELLS, configure
from four_marbles.layout import cases, pair
from four_marbles.servo import FourServoTrial

from reasoning_bench.robots import select_robot
from tools.check_four_inertia import DURATION_MS, ramp, servo


class FourInertiaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task="four-marbles")
        cls.layout = pair(0)[0]

    def trial(self, pattern=None, union=True):
        return FourServoTrial(
            self.layout, arm=self.arm, wrist_sensors=True, union_deck=union, pattern=pattern
        )

    def test_matched_layouts_are_opt_in(self):
        for seed in range(10):
            original = cases(seeds=[seed])
            paired = cases(seeds=[seed], paired=True)
            self.assertTrue(all(c.paired_ball is None for c in original))
            self.assertEqual({c.paired_ball for c in paired}, set(SHELLS))
            self.assertEqual({c.id for c in original}, {c.id for c in paired})
            for case in paired:
                self.assertEqual(case.layout, pair(seed)[0])
            self.assertNotEqual(original[0].layout, original[1].layout)

    def test_balanced_inertia_preserves_reset_and_refreshes_inverse_weights(self):
        solid = 0.4 * 0.003 * 0.006**2
        shell = solid * (1 - 0.8**5) / (1 - 0.8**3)
        for union in (False, True):
            with closing(self.trial(union=union)) as original:
                hashes = {original.scene_hash}
                for pattern, indices in SHELLS.items():
                    with closing(self.trial(pattern, union)) as twin:
                        m = twin.model
                        ids = [m.body(f"ball_{i}").id for i in range(4)]
                        expected = np.array([shell if i in indices else solid for i in range(4)])
                        np.testing.assert_allclose(
                            m.body_inertia[ids],
                            np.repeat(expected[:, None], 3, axis=1),
                            atol=0,
                            rtol=1e-12,
                        )
                        np.testing.assert_allclose(m.body_invweight0[ids, 1], 1 / expected)
                        np.testing.assert_allclose(
                            m.body_inertia[ids].sum(axis=0), 2 * (solid + shell), atol=0
                        )
                        for field in (
                            "body_mass",
                            "body_ipos",
                            "geom_size",
                            "geom_friction",
                            "geom_contype",
                            "geom_conaffinity",
                            "geom_matid",
                        ):
                            np.testing.assert_array_equal(
                                getattr(m, field), getattr(original.model, field)
                            )
                        for field in (
                            "qpos",
                            "ctrl",
                            "qvel",
                            "geom_xpos",
                            "geom_xmat",
                            "cam_xpos",
                            "cam_xmat",
                        ):
                            np.testing.assert_array_equal(
                                getattr(twin.data, field), getattr(original.data, field)
                            )
                        self.assertEqual(twin.data.time, 0)
                        hashes.add(twin.scene_hash)
                self.assertEqual(len(hashes), 3)
                for i in range(4):
                    np.testing.assert_allclose(
                        original.model.body(f"ball_{i}").inertia, solid, atol=0
                    )

    def test_only_one_configuration_before_observation_or_movement(self):
        with closing(self.trial()) as t:
            initial = t.scene_hash
            with self.assertRaises(ValueError):
                configure(t, "unknown")
            self.assertEqual(t.scene_hash, initial)
            configure(t, "opposite")
            with self.assertRaises(ValueError):
                configure(t, "diagonal")
        with closing(self.trial()) as t:
            t.step([1, 1] + [0.0] * 10)
            with self.assertRaises(ValueError):
                configure(t, "diagonal")

    def test_patterns_swap_measured_downhill_acceleration(self):
        ratio = 1.4 / (1 + 0.4 * (1 - 0.8**5) / (1 - 0.8**3))
        for dt in (1, 0.5, 0.25):
            for pattern in SHELLS:
                slab = ramp(pattern, "solid", dt)
                union = ramp(pattern, "union", dt)
                self.assertEqual(slab, union)
                self.assertEqual(union["elapsed_ms"], DURATION_MS)
                self.assertAlmostEqual(union["shell_solid_ratio"], ratio, delta=0.003)
                self.assertEqual(union["extra_contact_ms"], 0)
                shells = (0, 2) if pattern == "diagonal" else (1, 3)
                for i, speed in enumerate(union["speed_mm_s"]):
                    self.assertAlmostEqual(speed, 74.63 if i in shells else 82.55, delta=0.1)

    def test_same_motor_commands_different_motion(self):
        result = servo(render=False)
        self.assertTrue(result["public_reset_equal"])
        self.assertIsNone(result["reset_frames"])
        self.assertIsNone(result["first_different_twin_sensor_tick"])
        for name, run in result["motion"].items():
            self.assertEqual(run["seconds"], 2.05)
            for i, dx in enumerate(run["pitch_displacement_mm"]):
                self.assertAlmostEqual(dx, 14.78 if i in SHELLS.get(name, ()) else 16.35, delta=0.2)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_equal_initial_rgb_then_distinct_rolling_frames(self):
        result = servo(render=True)
        for name in ("overhead", "skylight"):
            camera = result["reset_frames"][name]
            self.assertTrue(camera["all_three_equal"])
            self.assertEqual(camera["shape"], [640, 640, 3])
        self.assertGreater(result["overhead_twin_pixels_changed_after_pitch"], 100)
