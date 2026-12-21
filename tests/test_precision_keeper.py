"""Geometry, sensory ambiguity and loaded release on the precision keeper."""

import os
import unittest
from contextlib import closing
from itertools import product

import numpy as np
from lab import precision_keeper
from lab.cameras import snapshot
from lab.core import Trial
from lab.double_keeper import ceiling_loads
from lab.experiment import decision_request, joint_library, picture
from lab.pads import PadFeedback


def measured_depths(t):
    """Derive both centers from the physical surfaces, independent of the witness."""
    depths = []
    for lip in ("first", "second"):
        floor = t.model.geom(f"{lip}_left_floor")
        ceiling = t.model.geom(f"{lip}_left_ceiling")
        lower = 1000 * (floor.pos[2] + floor.size[2])
        upper = 1000 * (ceiling.pos[2] - ceiling.size[2])
        np.testing.assert_allclose(upper - lower, 14)
        depths.append(round(64 - (upper + lower) / 2, 4))
    return tuple(depths)


class PrecisionKeeperTests(unittest.TestCase):
    def test_two_full_matrices_with_identical_public_inputs(self):
        for seed, level in ((191, 1), (210, 1), (192, 2), (209, 3)):
            self.assertFalse(precision_keeper.covered(seed, level))
            with self.assertRaises(ValueError):
                precision_keeper.build(seed, level)
        pairs, initial = [], None
        for seed in range(192, 210):
            with closing(Trial(precision_keeper.build(seed, 1))) as t:
                self.assertEqual(t.budget, 20)
                self.assertFalse(t.initial)
                self.assertEqual(set(joint_library(t)), {"approach"})
                pairs.append(measured_depths(t))
                view = (decision_request(t, [], "servo", None, camera_only=True), snapshot(t))
                if initial is None:
                    initial = view
                self.assertEqual(initial, view)
        self.assertEqual(pairs[:9], list(product((12, 18, 24), repeat=2)))
        shifted = list(product((12.5, 18.5, 23.5), repeat=2))
        self.assertCountEqual(pairs[9:], shifted)
        self.assertNotEqual(pairs[9:], shifted)

    def test_frozen_witness_holds_both_ceilings_for_250_ms_at_both_steps(self):
        for seed in range(192, 210):
            landing = []
            for dt in (0.002, 0.001):
                with (
                    self.subTest(seed=seed, dt=dt),
                    closing(Trial(precision_keeper.build(seed, 1), dt=dt)) as t,
                ):
                    if dt == 0.002:
                        commands = joint_library(t, privileged=True)["seat"]
                    first, second = measured_depths(t)
                    for n, command in enumerate(commands, 1):
                        t.act(command)
                        if n in (4, 5):
                            self.assertTrue(0.031 < t.data.qpos[0] < 0.036)
                            self.assertAlmostEqual(
                                -1000 * t.data.qpos[1], first if n == 4 else second, delta=0.8
                            )
                        if n == 6:
                            self.assertGreater(t.force, 1)
                            self.assertFalse(t.success())
                    for _ in range(round(0.25 / t.dt)):
                        t._step()
                        self.assertTrue(t.success())
                        self.assertGreater(t.arm.tip(t.data)[2], 0.08)
                    self.assertFalse(t.external)
                    self.assertLess(t.penetration, 0.0005)
                    landing.append(1000 * t.data.qpos[0])
                    self.assertAlmostEqual(-1000 * t.data.qpos[1], second - 2, delta=0.1)
                    np.testing.assert_allclose(
                        ceiling_loads(t.data), (second - 2) * 0.34 / 2, atol=0.05
                    )
            self.assertAlmostEqual(*landing, delta=0.5)

    def test_blocked_middle_probe_does_not_identify_which_way_to_correct(self):
        # The same stroke hits a vertical wall if the center is 6 mm higher
        # or 6 mm lower. A second observation is needed to tell them apart.
        readings = {}
        for seed in (196, 193, 199, 195, 197):
            with closing(Trial(precision_keeper.build(seed, 1))) as t:
                if seed == 196:
                    commands = joint_library(t, privileged=True)["seat"]
                t.pads = PadFeedback(t.model, t.dt)
                for n, cmd in enumerate(commands, 1):
                    t.act(cmd)
                    if n == 4 and seed in (193, 199):
                        self.assertAlmostEqual(1000 * t.data.qpos[0], 9, delta=0.2)
                    if n == 6 and seed in (195, 197):
                        self.assertAlmostEqual(1000 * t.data.qpos[0], 36, delta=0.2)
                self.assertFalse(t.error)
                self.assertEqual(t.success(), seed == 196)
                readings[seed] = t.pads.history

        for low, high, index in ((193, 199, 3), (195, 197, 5)):
            for seed in (low, high):
                self.assertEqual(readings[196][:index], readings[seed][:index])
                self.assertNotEqual(readings[196][index], readings[seed][index])
            np.testing.assert_allclose(
                readings[low][index]["normal_n"], readings[high][index]["normal_n"], atol=0.01
            )

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_identical_reset_views(self):
        views = set()
        for seed in range(192, 210):
            with closing(Trial(precision_keeper.build(seed, 1))) as t:
                views.add(picture(t))
        self.assertEqual(len(views), 1)
