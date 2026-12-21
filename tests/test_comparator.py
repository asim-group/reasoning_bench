"""Direct force measurements, routing and loaded seats on the two-ended gauge."""

import os
import unittest
from contextlib import closing

import numpy as np
from lab import comparator
from lab.catalog import build
from lab.core import Trial
from lab.experiment import decision_request, joint_library, picture
from lab.keeper import PadMonitor, cohort

from examples.comparator import Policy, Reversed


class ComparatorTests(unittest.TestCase):
    def test_registration_and_access(self):
        for seed, level in ((223, 1), (236, 1), (224, 2)):
            self.assertFalse(comparator.covered(seed, level))
            with self.assertRaises(ValueError):
                comparator.build(seed, level)
        self.assertEqual(cohort(225, 1), range(224, 230))
        self.assertEqual(cohort(235, 1), range(230, 236))
        with closing(Trial(build("spring-latch", 224, 1))) as t:
            self.assertEqual(set(joint_library(t)), {"approach"})
            self.assertEqual(t.initial, {})
            message = str(decision_request(t, [], "servo", None, camera_only=True))
            self.assertNotIn("waypoint_library", message)
            self.assertNotIn("front_left_stop", message)

    def test_two_samples_then_a_sustained_loaded_release(self):
        for seed in range(224, 236):
            for dt in (0.002, 0.001):
                with (
                    self.subTest(seed=seed, dt=dt),
                    closing(Trial(comparator.build(seed, 1), dt=dt)) as t,
                ):
                    actor = Policy()
                    t.pads = t.pad_monitor = PadMonitor(t, "guard")
                    while (action := actor.act({"pad_history": t.pads.history})) != "stop":
                        t.act(action)
                        self.assertFalse(t.error)
                        self.assertIsNone(t.pad_monitor.interruption)
                    self.assertLessEqual(t.used, 13)
                    self.assertFalse(t.external)
                    self.assertLess(t.penetration, 0.0005)
                    self.assertLess(t.peak_force, 40)
                    end = "rear" if actor.choose() else "front"
                    for _ in range(round(0.25 / dt)):
                        t._step()
                        self.assertTrue(t.success())
                    np.testing.assert_allclose(
                        comparator.roof_loads(t.data, end), [1.02, 1.02], atol=0.05
                    )
                    self.assertGreater(t.arm.tip(t.data)[2], 0.10)

    def test_wrong_bin_stops_before_release(self):
        for seed in (224, 225):
            with closing(Trial(comparator.build(seed, 1))) as t:
                actor = Reversed()
                t.pads = PadMonitor(t, "report")
                while not t.error:
                    action = actor.act({"pad_history": t.pads.history})
                    self.assertNotEqual(action, "stop")
                    t.act(action)
                self.assertEqual(t.error, "wrong_bin")
                self.assertAlmostEqual(abs(t.data.joint("track_A").qpos[0]), 0.03, delta=0.0003)
                self.assertFalse(t.success())
                with self.assertRaisesRegex(ValueError, "ended"):
                    t.act(action)

    def test_force_interrupt_stops_a_deep_probe_and_allows_withdrawal(self):
        for dt in (0.002, 0.001):
            with closing(Trial(comparator.build(224, 1), dt=dt)) as t:
                t.pads = t.pad_monitor = PadMonitor(t, "force")
                from examples.comparator import _CROSS, _FRONT, _START

                for command in _START:
                    t.act(list(command))
                depths = []
                t.on_step = lambda trial, depths=depths: depths.append(-trial.data.qpos[1])
                t.act(list(_FRONT[1]))
                self.assertEqual(t.pad_monitor.interruption, "load")
                self.assertFalse(t.error)
                self.assertLess(t.peak_force, 40)
                self.assertAlmostEqual(max(depths), 0.016, delta=0.00005)
                # The spring lifts slightly while the joint servos hold the interrupted pose.
                self.assertGreater(depths[-1], 0.015)
                self.assertLess(depths[-1], max(depths))
                t.act(list(_CROSS[0]))
                self.assertIsNone(t.pad_monitor.interruption)
                self.assertLess(-t.data.qpos[1], 0.012)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_matched_reset_images(self):
        images = set()
        for seed in range(224, 236):
            with closing(Trial(comparator.build(seed, 1))) as t:
                images.add(picture(t))
        self.assertEqual(len(images), 1)
