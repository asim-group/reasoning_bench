"""Physical channels, access clearances and an isolated last-seat witness."""

import unittest
from dataclasses import replace

import mujoco as mj
import numpy as np
from four_marbles.guards import BOXES, guards
from four_marbles.scene import xml
from four_marbles.stagger import deflect, shallow

from tools.check_four_deflect import geometry, witness


class DeflectTests(unittest.TestCase):
    def test_only_the_deep_seats_receive_attached_guards(self):
        for guarded, original in zip(deflect(0), shallow(0), strict=True):
            self.assertEqual(replace(guarded, guarded=False), original)
            self.assertNotIn("guard_", xml(original))
            m = mj.MjModel.from_xml_string(xml(guarded))
            data = mj.MjData(m)
            mj.mj_forward(m, data)
            self.assertEqual(
                {i for i, *_ in guards(guarded)}, set(range(4)) - set(guarded.shallow_pair)
            )
            for i, center, normal, tangent in guards(guarded):
                shield = m.body(f"shield_{i}")
                self.assertAlmostEqual(shield.mass[0], 0.0028)
                self.assertEqual(shield.parentid[0], m.body("carriage").id)
                self.assertEqual(shield.jntnum[0], 0)
                for name, x, y, w, length in BOXES:
                    g = m.geom(f"guard_{i}_{name}")
                    xyz = data.geom_xpos[g.id] * 1000
                    np.testing.assert_allclose(
                        xyz[:2], center + x * normal + y * tangent, atol=1e-6
                    )
                    self.assertAlmostEqual(xyz[2], 5)
                    np.testing.assert_allclose(g.size * 2000, [w, length, 10])
                    self.assertEqual((g.contype[0], g.conaffinity[0]), (1, 2))
            self.assertAlmostEqual(m.body_subtreemass[m.body("carriage").id], 0.1856)

    def test_no_direct_approach_but_clear_detours_on_both_sides_of_each_pair(self):
        summary = geometry()
        self.assertEqual(summary["blocked_direct_paths"], 160)
        clear = summary["min_clearance_mm"]
        self.assertGreater(clear["rail"], 3.5)
        self.assertGreater(clear["guard"], 5.5)
        self.assertGreater(clear["other_seated_balls"], 35)
        self.assertGreater(clear["reset_to_guard"], 9)

    def test_straight_attempt_stops_but_going_around_retains_all_three(self):
        direct, _ = witness("diagonal", False)
        self.assertEqual(direct["outcome"], "time_limit")
        self.assertIn("guard_1_back", direct["first_contacts_ms"])
        self.assertGreater(direct["peak_guard_n"], 0)
        self.assertEqual(sum(direct["final_seated"]), 3)
        around, _ = witness("diagonal", True)
        self.assertEqual(around["outcome"], "success")
        self.assertEqual(around["hold_ms"], 400)
        self.assertEqual(around["first_contacts_ms"], {})
        self.assertEqual(around["min_others_seated"], 3)
        self.assertLess(around["max_other_drift_mm"], 0.5)
