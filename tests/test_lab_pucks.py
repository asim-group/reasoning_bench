"""Regression tests for the free-body table and its negative controls."""

import json
import unittest
from contextlib import closing

import mujoco as mj
import numpy as np
from lab.core import Trial
from lab.pucks import TASKS, build


class SlidingTests(unittest.TestCase):
    def test_curriculum_and_contact_driven_reference(self):
        for name in TASKS:
            self.assertGreater(len({build(name, i, 2).world for i in range(6)}), 1)
            for level in (1, 2, 3):
                design = build(name, 0, level)
                self.assertLessEqual(len(design.reference), design.budget)
                self.assertTrue(set(design.reference) <= set(design.skills))
                with self.subTest(name=name, level=level), closing(Trial(design)) as t:
                    json.dumps(t.initial, allow_nan=False)
                    # Workpieces have free joints. Only the Panda is actuated.
                    np.testing.assert_array_equal(t.model.jnt_type[:-9], mj.mjtJoint.mjJNT_FREE)
                    for stroke in design.reference:
                        self.assertFalse(t.success())
                        t.act(stroke)
                        self.assertFalse(t.error)
                    self.assertGreater(t.contacts, 0)
                    self.assertLess(t.penetration, 0.002)
                    self.assertLess(t.peak_speed, 1.0)
                    self.assertTrue(t.success())
                    t._settle(0.25)
                    self.assertTrue(t.success())
                    self.assertFalse(t.external)
                    np.testing.assert_array_equal(t.data.qfrc_actuator[:-9], 0)

    def test_matched_visible_lanes_require_different_release_speeds(self):
        designs = [build("shuffleboard", seed, 3) for seed in (0, 4)]
        self.assertEqual(designs[0].prompt, designs[1].prompt)
        self.assertEqual(designs[0].skills, designs[1].skills)
        with closing(Trial(designs[0])) as a, closing(Trial(designs[1])) as b:
            self.assertEqual(a.initial, b.initial)
            np.testing.assert_allclose(a.data.geom_xpos, b.data.geom_xpos, atol=1e-8)
            grippy = a.act("brass_360")
            slick = b.act("brass_360")
            self.assertGreater(slick["brass_mm"][0] - grippy["brass_mm"][0], 15)
            self.assertEqual(grippy["blue_mm"], slick["blue_mm"])
            # Repeat identical commands. Only one wax should land in the ring.
            a.act("blue_360")
            b.act("blue_360")
            self.assertTrue(a.success())
            self.assertFalse(b.success())

    def test_relay_requires_the_intermediate_collision(self):
        design = build("relay-impact", 0, 3)
        with closing(Trial(design)) as t:
            # Remove striker-to-receiver collision but preserve hand and table contacts.
            geom = t.model.body("striker").geomadr[0]
            t.model.geom_conaffinity[geom] = 1
            t.model.geom_conaffinity[t.model.body("receiver").geomadr[0]] = 1
            t.act(design.reference[0])
            self.assertGreater(t.contacts, 0)
            self.assertFalse(t.success())
            self.assertGreater(t.observe()["amber_mm"][0], 20)
            np.testing.assert_allclose(t.observe()["blue_mm"], [6, 0], atol=0.2)

    def test_domino_cascade_stays_within_contact_tolerance(self):
        design = build("domino-fork", 0, 2)
        with closing(Trial(design, dt=0.001)) as t:
            for stroke in design.reference:
                t.act(stroke)
            self.assertTrue(t.success())
            self.assertLess(t.penetration, 0.002)
            for branch, fallen in t.observe()["fallen_counts"].items():
                self.assertEqual(fallen, 5 if branch in design.reference else 0)

    def test_slot_rejects_misaligned_entry(self):
        design = build("slot-turn", 3, 3)
        with closing(Trial(design)) as t:
            # The billet is outside the feed path until the guide straightens it.
            t.act(design.reference[-1])
            self.assertFalse(t.success())
            self.assertGreater(abs(t.observe()["yaw_deg"]), 10)
