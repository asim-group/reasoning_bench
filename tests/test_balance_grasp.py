"""Counterfactual grasp and sensor checks for the motor-driven Panda."""

import unittest
from contextlib import closing

from balance.control import BalanceTrial
from balance.layout import pair
from four_marbles.control import FourMarblesTrial
from four_marbles.layout import cases

from reasoning_bench.live import _telemetry
from reasoning_bench.presets import PRESETS
from reasoning_bench.protocol import BALANCE, FOUR_MARBLES
from tools.check_grasp import grasp


class ContactTests(unittest.TestCase):
    def test_only_friction_holds_a_lifted_weight(self):
        normal = grasp()
        slippery = grasp(0.01)
        for condition in (normal, slippery):
            self.assertEqual(condition["peak_external_pivot_torque_nm"], 0)
            self.assertEqual(condition["mocap_bodies"], 0)
            self.assertEqual(condition["welds"], 0)
            self.assertTrue(condition["within_urdf_limits"])
            self.assertGreater(condition["first_bilateral_contact_s"], 3.0)
        self.assertEqual(normal["outcome"], "success")
        self.assertGreater(normal["max_weight_center_height_mm"], 330)
        self.assertGreater(normal["last_release_s"], 7.5)
        # Tilting the gripper shifts load between the jaws. Check the
        # commanded squeeze and the physical differential separately.
        left, right = normal["mean_forces_above_300mm_n"]
        self.assertAlmostEqual((left + right) / 2, 12, delta=0.25)
        self.assertLess(abs(left - right), 0.3 * 9.81)
        self.assertEqual(slippery["outcome"], "dropped")
        self.assertLess(slippery["max_weight_center_height_mm"], 26)
        self.assertIsNone(slippery["mean_forces_above_300mm_n"])

    def test_load_must_be_between_the_jaws(self):
        with closing(BalanceTrial(pair(0)[0], arm=PRESETS["panda"])) as trial:
            trial.data.joint("free0").qpos[1] -= 0.055
            trial.step("place 0 80")
            self.assertEqual(trial.reason, "missed_grasp")
            self.assertEqual(trial.pad_forces(), (0, 0))

    def test_live_display_uses_measured_values(self):
        with closing(BalanceTrial(pair(0)[0], arm=PRESETS["panda"])) as trial:
            first, second = _telemetry(BALANCE, trial)
            self.assertIn("Stops L/R", first)
            self.assertIn("-18.00 deg", first)
            self.assertIn("70.0 mm", second)
            self.assertIn("0.0 / 0.0 N", second)
        with closing(FourMarblesTrial(cases()[0].layout)) as tray:
            tray.velocity[:, 0] = [0.001, -0.002, 0.003, 0.004]
            first, second = _telemetry(FOUR_MARBLES, tray)
            self.assertIn("Pitch", first)
            self.assertIn("1.0   2.0   3.0   4.0 mm/s", second)
