"""Load transfer and negative controls for the optional SO-101 contact stand."""

import unittest
from contextlib import closing

import mujoco as mj
import numpy as np
from marble_maze.layout import pair
from marble_maze.servo import ServoTrial
from marble_maze.support import ContactStandTrial

from reasoning_bench.robots import select_robot
from tools.check_marble_support import measure, scripts


class SupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task="marble-maze")
        cls.layout = pair(0, maze="runoff")[0]
        cls.commands = scripts()

    def trial(self, **kwargs):
        return ContactStandTrial(self.layout, arm=self.arm, **kwargs)

    def test_isolated_masks_without_inertia_or_reset_changes(self):
        opts = {"arm": self.arm, "ball": "shell", "camera": "perspective", "occlusion": "hard"}
        with (
            closing(ContactStandTrial(self.layout, **opts)) as t,
            closing(ServoTrial(self.layout, **opts)) as old,
        ):
            m, d = t.model, t.data
            self.assertTrue(old.data.eq_active[old.stand])
            self.assertFalse(m.eq_active0[t.stand])
            self.assertFalse(d.eq_active.any())
            np.testing.assert_array_equal(m.body_mass, old.model.body_mass)
            np.testing.assert_array_equal(m.body_inertia, old.model.body_inertia)
            np.testing.assert_array_equal(d.qpos, old.data.qpos)
            self.assertNotEqual(t.scene_hash, old.scene_hash)
            for name in ("support_left", "support_right", "sill_left", "sill_right"):
                i = m.geom(name).id
                self.assertFalse(m.geom_contype[i] & m.geom_conaffinity[t.ball_geom])
                self.assertFalse(m.geom_conaffinity[i] & m.geom_contype[t.ball_geom])
            mj.mj_resetData(m, d)
            self.assertFalse(d.eq_active[t.stand])

    def test_rest_supports_weight_without_counting_marble_impacts(self):
        with closing(self.trial()) as t:
            row, _ = measure(t, self.commands["rest"][:6], 1)
            self.assertFalse(t.done, row)
            self.assertFalse(t.grasped)
            self.assertEqual(t.contact_steps, 0)
            self.assertGreater(t.peak, 0)
            self.assertLess(t.peak, 0.1)
            self.assertGreater(row["end_contacts"], 0)
            self.assertTrue(all(v > 0 for v in row["end_support_n"]))
            self.assertAlmostEqual(sum(row["end_support_n"]), 0.183 * 9.81, delta=0.001)
            self.assertLess(row["end_height_mm"], 0)
            self.assertGreater(row["end_height_mm"], -0.10)
            # Falsification control. Remove contacts in this disposable model.
            # The ungripped tray should immediately accelerate in free fall.
            m, d = t.model, t.data
            m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
            mj.mj_forward(m, d)
            self.assertAlmostEqual(d.qacc[2], -9.81, places=6)

    def test_late_single_latch_and_lift_at_two_resolutions(self):
        commands = self.commands["delayed_right"]
        with closing(ServoTrial(self.layout, arm=self.arm)) as welded:
            before, _ = measure(welded, commands, 1)
            self.assertEqual(before["outcome"], "handle_overload")
            self.assertGreater(before["peak_grip_n"], 4)
        readings = []
        for parts in (1, 2):
            with self.subTest(parts=parts), closing(self.trial()) as t:
                row, trace = measure(t, commands, parts)
                self.assertFalse(t.done, row)
                self.assertTrue(t.lifted)
                self.assertEqual(t.contact_steps, 0)
                self.assertEqual(row["contacts_while_raised"], 0)
                self.assertEqual(row["end_contacts"], 0)
                self.assertLess(row["peak_grip_n"], 3.0)
                self.assertLess(row["peak_penetration_mm"], 0.1)
                self.assertAlmostEqual(row["end_height_mm"], 64, delta=0.1)
                self.assertAlmostEqual(row["end_grip_sum_n"], 0.183 * 9.81, delta=0.001)
                self.assertTrue(np.all(trace[:, 2:4] >= -1e-8))
                readings.append(row)
        for key, tolerance in (("last_contact_ms", 2), ("peak_grip_n", 0.08)):
            self.assertAlmostEqual(readings[0][key], readings[1][key], delta=tolerance)

    def test_tilt_moves_the_ball_after_supports_unload(self):
        displacements = []
        for parts in (1, 2):
            with self.subTest(parts=parts), closing(self.trial()) as t:
                row, _ = measure(t, self.commands["pickup_tilt"], parts)
                self.assertFalse(t.done, row)
                self.assertTrue(t.lifted)
                self.assertEqual(row["contacts_while_raised"], 0)
                self.assertEqual(row["end_support_n"], [0, 0])
                self.assertGreater(np.linalg.norm(row["ball_displacement_mm"]), 10)
                displacements.append(row["ball_displacement_mm"])
        np.testing.assert_allclose(*displacements, atol=0.3)

    def test_supported_grasp_still_requires_two_hands(self):
        with closing(self.trial()) as t:
            t.step([1, 0] + [0.0] * 10)
            self.assertFalse(t.done)
            self.assertFalse(t.grasped)
            self.assertFalse(t.data.eq_active[t.stand])
            t.step([0, 0, 0.001] + [0.0] * 9)
            self.assertEqual(t.reason, "unsecured")


if __name__ == "__main__":
    unittest.main()
