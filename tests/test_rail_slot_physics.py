"""Independent passive mechanics and numerical sensitivity of the drive slot."""

import unittest
from contextlib import closing

import numpy as np
from lab.core import Trial
from lab.reversing_rail import build

from tools.audit_rail_slot import SUBSTEPS, audit, branch, inspect, launch


class RailSlotPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.negative = audit(32)
        cls.positive = audit(33, (4,))
        cls.geared = audit(34, (4, 32))

    def test_isolated_launch_preserves_settled_state(self):
        with closing(Trial(build(36, 3))) as t:
            rig = inspect(t, 36)
            self.assertAlmostEqual(rig.play, 0.004)
            self.assertAlmostEqual(rig.driver, 0.12)
            self.assertAlmostEqual(rig.cart, 0.35)
            self.assertTrue(0.26 < rig.effective < rig.cart)
            time, q, v = t.data.time, t.data.qpos.copy(), t.data.qvel.copy()
            launch(branch(t), rig, True)
            self.assertEqual(t.data.time, time)
            np.testing.assert_array_equal(t.data.qpos, q)
            np.testing.assert_array_equal(t.data.qvel, v)
        with self.assertRaisesRegex(ValueError, "Development"):
            audit(40)

    def test_decay_until_flank_and_momentum_transfer(self):
        for result, steps in ((self.negative, SUBSTEPS), (self.geared, (4, 32))):
            self.assertGreater(result["reversal"]["free_ms"], 2 * result["centre"]["free_ms"])
            for key in ("centre", "reversal"):
                s = result[key]
                delay = np.array(s["first_load_ms"]) - s["free_ms"]
                self.assertTrue(np.all((delay >= 0) & (delay <= 2 / np.array(steps))))
                np.testing.assert_allclose(s["incoming_mm_s"], s["free_end_mm_s"], atol=0.16)
                np.testing.assert_allclose(
                    s["matched_cart_mm_s"], s["momentum_match_mm_s"], atol=0.001
                )
                self.assertLess(max(s["momentum_error_uns"]), 0.1)
                self.assertTrue(np.all(np.array(s["loaded_ms"]) < s["clear_ms_after_hit"]))
                self.assertTrue(np.all(np.array(s["unloaded_mj"]) < s["before_mj"]))
                self.assertLess(max(s["max_gain_mj"]), 1e-8)
                self.assertLess(max(s["max_work_error_uj"]), 0.5)
                self.assertLess(s["max_work_error_uj"][-1], 0.2 * s["max_work_error_uj"][0])

    def test_flipping_ratio_reverses_cart_without_changing_impulse(self):
        for key in ("centre", "reversal"):
            a, b = self.negative[key], self.positive[key]
            self.assertAlmostEqual(a["matched_cart_mm_s"][0], -b["matched_cart_mm_s"][0], places=5)
            self.assertAlmostEqual(a["impulse_mns"][0], b["impulse_mns"][0], places=5)
            self.assertAlmostEqual(a["before_mj"][0], b["before_mj"][0], places=6)

    def test_capture_boundary_flip_and_unambiguous_stop_controls(self):
        for result in (self.negative, self.geared):
            for reasons in result["limit_results"]:
                self.assertEqual(reasons[-3:], ["transmission_overload", "end_stop", "end_stop"])
        # The 1.15 m/s stress release is near the 1 mm limit. A coarser clock
        # can mask an overload, even with no arm touching the apparatus.
        checks = [r[1] for r in self.negative["limit_results"]]
        self.assertEqual(checks, ["no_trip"] + 3 * ["transmission_overload"])
        excursion = [r[1] for r in self.negative["stress_excursion_mm"]]
        self.assertLess(excursion[0], 1)
        self.assertGreater(min(excursion[1:]), 1)
