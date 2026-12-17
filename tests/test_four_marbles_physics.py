"""Headless contact, settling and escape checks for the open four-ball tray."""

import unittest
from itertools import combinations
from math import dist, hypot

import mujoco as mj
import numpy as np
from four_marbles.control import FourMarblesTrial
from four_marbles.layout import BUDGET, DEPTH, DWELL_MS, SPEED_LIMIT, Layout, cases, pair
from four_marbles.scene import HALF_WIDTH
from marble_maze.control import LIFT, MAX_TILT, handles
from marble_maze.scene import RADIUS

from reasoning_bench.robots import select_robot


class FourMarblesPhysicsTests(unittest.TestCase):
    def setUp(self):
        self.cluster = pair(0)[0]
        self.pockets = self.cluster.pockets

    def trial(self, starts, *, depth=DEPTH, **kwargs):
        trial = FourMarblesTrial(Layout(starts, self.pockets, depth), **kwargs)
        self.addCleanup(trial.close)
        return trial

    def test_pairs_mirror_nonoverlapping_clusters_and_vary_socket_difficulty(self):
        for split, count in (("smoke", 2), ("dev", 20), ("test", 60)):
            suite = cases(split)
            self.assertEqual(len({case.id for case in suite}), count)
            self.assertEqual(suite, cases(split))
            for case in suite:
                a, b = pair(case.seed)
                if case.seed % 2:
                    self.assertLess(b.depth, a.depth)
                    self.assertLess(a.depth, DEPTH)
                    np.testing.assert_allclose(np.abs(a.pockets) - np.abs(b.pockets), 0.002)
                else:
                    self.assertEqual(a.pockets, b.pockets)
                self.assertEqual(a.marbles, tuple((-x, y) for x, y in reversed(b.marbles)))
                balls = case.layout.marbles
                self.assertLess(max(hypot(*p) for p in balls), 0.05)
                self.assertGreater(min(dist(x, y) for x, y in combinations(balls, 2)), 2 * RADIUS)
        for seeds in ((), (-1,), (1, 1), (True,)):
            with self.assertRaises(ValueError):
                cases(seeds=seeds)

    def test_four_free_spheres_exchange_momentum(self):
        t = self.trial(((-0.018, 0), (0.009, 0), (0, 0.04), (0, -0.04)))
        self.assertEqual(t.step_limit, BUDGET)
        self.assertEqual(t.model.neq, 3)  # Two handle welds and the stand.
        for i in range(4):
            self.assertEqual(t.model.joint(f"marble_{i}").type[0], mj.mjtJoint.mjJNT_FREE)
        t.data.joint("marble_0").qvel[:] = [0.2, 0, 0, 0, 0.2 / RADIUS, 0]
        t.step([0] * 5)
        self.assertAlmostEqual(t.marbles()[1][2], 0, delta=1e-5)
        t.step([0] * 5)
        moving, struck, *others = t.marbles()
        self.assertGreater(struck[2], 0.05)
        self.assertLess(moving[2], struck[2])
        np.testing.assert_allclose(np.asarray(others)[:, 2:], 0, atol=1e-5)
        self.assertGreater(t.contact_steps, 0)

    def test_slopes_settle_under_gravity_and_require_a_raised_hold(self):
        # Approach all four seats off-centre, with the ball identities reversed.
        t = self.trial(tuple((x + 0.006, y) for x, y in reversed(self.pockets)))
        for _ in range(6):
            t.step([0] * 5)
        self.assertGreater(np.linalg.norm(t.velocity[0]), SPEED_LIMIT)
        self.assertFalse(any(t.occupied()))
        for _ in range(50):
            t.step([0] * 5)
        self.assertTrue(all(t.occupied()))
        self.assertEqual(t.dwell, 0)
        self.assertFalse(t.done)
        # A sphere tangent to all four sloping faces rests above their apex.
        height = RADIUS * hypot(1, DEPTH / HALF_WIDTH) - DEPTH
        np.testing.assert_allclose(t.local[:, 2], height, atol=0.00002)
        for _ in range(30):
            t.step(handles(LIFT if t.grasped else 0))
            if t.done:
                break
        self.assertEqual(t.reason, "success")
        self.assertEqual(t.dwell, DWELL_MS)
        self.assertEqual(t.result()["seated"], 4)

    def test_hard_pitch_ejects_previously_seated_marbles_on_so101(self):
        _, arms = select_robot("so101", task="four-marbles")
        t = self.trial(self.pockets, arm=arms)
        for _ in range(30):
            t.step(handles(LIFT if t.grasped else 0))
            if t.lifted:
                break
        self.assertGreater(t.dwell, 0)
        self.assertEqual(t.result()["seated"], 4)
        for _ in range(14):
            t.step(handles(LIFT, pitch=MAX_TILT))
        self.assertFalse(t.done)
        self.assertEqual(t.dwell, 0)
        self.assertEqual(t.result()["seated"], 0)
        self.assertEqual(t.result()["best_seated"], 4)
        self.assertGreater(t.local[0, 0] - self.pockets[0][0], 2 * HALF_WIDTH)

    def test_three_seats_cannot_win_even_after_a_long_hold(self):
        t = self.trial((*self.pockets[:3], (0, 0)), step_limit=32)
        for _ in range(32):
            t.step(handles(LIFT if t.grasped else 0))
        self.assertTrue(t.lifted)
        self.assertEqual(t.occupied(), [True, True, True, False])
        self.assertEqual(t.dwell, 0)
        self.assertEqual(t.reason, "control_budget")

    def test_same_pitch_dislodges_marbles_only_from_shallower_sockets(self):
        # Isolate seat depth with equal centres and exactly the same control inputs.
        starts = (*self.pockets[:3], (0, 0))
        deep = self.trial(starts)
        shallow = self.trial(starts, depth=pair(1)[1].depth)
        for t in (deep, shallow):
            for _ in range(20):
                t.step(handles(LIFT if t.grasped else 0))
            self.assertEqual(t.result()["seated"], 3)
            for n in range(1, 33):
                t.step(handles(LIFT, pitch=0.115 * min(1, n / 8)))
        self.assertEqual(deep.result()["seated"], 3)
        self.assertEqual(shallow.result()["seated"], 0)
