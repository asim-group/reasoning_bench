"""Interior socket geometry and response to identical direct-joint pulses."""

import unittest
from contextlib import closing
from math import hypot, pi

import mujoco as mj
import numpy as np
from four_marbles.layout import CORNERS, cases
from four_marbles.layout import pair as original_pair
from four_marbles.scene import HALF_WIDTH
from four_marbles.servo import FourServoTrial
from four_marbles.stagger import pair, shallow
from marble_maze.scene import RADIUS

from reasoning_bench.robots import select_robot
from tools.check_four_stagger import geometry, pulse


class StaggerTests(unittest.TestCase):
    def test_wide_seats_keep_only_the_two_depths_and_preserve_hidden_twins(self):
        for seed in range(10):
            wide = shallow(seed)
            for layout, reference in zip(wide, pair(seed), strict=True):
                self.assertEqual(layout.marbles, reference.marbles)
                self.assertEqual(layout.pockets, reference.pockets)
                self.assertCountEqual(layout.depths(), [0.0004] * 2 + [0.0009] * 2)
                result = geometry(layout)
                self.assertLess(result["max_facet_error_nm"], 1)
                self.assertGreaterEqual(result["min_wall_gap_mm"], 7.5)
            self.assertNotEqual(wide[0].shallow_pair, wide[1].shallow_pair)
            twins = cases(seeds=[seed], maze="shallow", paired=True)
            self.assertEqual({c.layout for c in twins}, {wide[0]})
            self.assertTrue(all(c.id.startswith("fh-") for c in twins))

    def test_identical_tilt_can_eject_only_the_shallow_seats(self):
        layout = shallow(0)[0]
        for dt in (1, 0.5):
            weak = pulse(layout, pi / 4, 0.024, dt)
            self.assertEqual(weak["end_seated"], 3)
            strong = pulse(layout, pi / 4, 0.045, dt)
            self.assertEqual(strong["end_seated"], 1)
            self.assertIsNone(strong["ball_pair_ms"])
            self.assertIsNone(strong["wall_ms"])
            self.assertEqual(
                [i for i, t in enumerate(strong["first_exit_ms"]) if t],
                list(layout.shallow_pair),
            )

    def test_inset_positions_and_independent_reflections(self):
        for seed in (*range(10), *range(100, 130)):
            a, b = pair(seed)
            self.assertEqual((a, b), pair(seed))
            self.assertEqual(a.depth, b.depth)
            self.assertGreaterEqual(a.depth, 0.00048)
            self.assertLessEqual(a.depth, 0.00056)
            self.assertEqual({(x, -y) for x, y in a.pockets}, set(b.pockets))
            self.assertNotEqual({(-x, y) for x, y in a.pockets}, set(b.pockets))
            for layout, original in zip((a, b), original_pair(seed), strict=True):
                self.assertFalse(original.staggered)
                self.assertTrue(layout.staggered)
                self.assertEqual(layout.marbles, original.marbles)
                points = np.asarray(layout.pockets)
                np.testing.assert_array_equal(np.sign(points), CORNERS)
                self.assertGreaterEqual(abs(points).min(), 0.027)
                self.assertLessEqual(abs(points).max(), 0.080)
                long_x = abs(points[:, 0]) > abs(points[:, 1])
                self.assertTrue(np.all(long_x != np.roll(long_x, 1)))
                gaps = points[:, None, :] - np.asarray(layout.marbles)
                self.assertGreater(np.linalg.norm(gaps, axis=2).min(), 0.030)

    def test_separate_ids_and_shell_pairing(self):
        for seed in (0, 1, 106):
            normal = cases(seeds=[seed])
            staggered = cases(seeds=[seed], maze="stagger")
            twins = cases(seeds=[seed], maze="stagger", paired=True)
            self.assertTrue(all(c.id.startswith("fm-") for c in normal))
            self.assertTrue(all(c.id.startswith("fs-") for c in staggered))
            self.assertEqual({c.layout for c in staggered}, set(pair(seed)))
            self.assertEqual({c.layout for c in twins}, {pair(seed)[0]})
            self.assertEqual({c.paired_ball for c in twins}, {"diagonal", "opposite"})

    def test_compiled_slab_and_slope_coverage(self):
        for seed in (0, 1, 3, 7, 101, 129):
            for layout in pair(seed):
                result = geometry(layout)
                self.assertLess(result["max_facet_error_nm"], 1.0)
                self.assertGreaterEqual(result["min_wall_gap_mm"], 11.5)

    def test_no_flat_contact_under_any_marble_in_a_seat(self):
        _, arms = select_robot("so101", task="four-marbles")
        layout = pair(0)[0]
        with closing(FourServoTrial(layout, arm=arms, pattern="diagonal")) as t:
            self.assertIsNotNone(t.union_deck)
            self.assertEqual(t.model.geom("deck_0").size[0], 0.012)
            # Just below exact four-facet tangency, all four slopes must
            # contact each ball. A leftover covering plate would also touch.
            height = RADIUS * hypot(1, layout.depth / HALF_WIDTH) - layout.depth
            balls = t.data.qpos[7:35].reshape(4, 7)
            balls[:, :2] = layout.pockets
            balls[:, 2] = height - 0.000004
            t.union_deck.update()
            mj.mj_forward(t.model, t.data)
            for i, ball in enumerate(t.union_deck.balls):
                partners = [
                    t.model.geom(g).name
                    for c in t.data.contact
                    if ball in c.geom
                    for g in c.geom
                    if g != ball
                ]
                self.assertCountEqual(
                    partners, [f"socket_{i}_{axis}_{side}" for axis in (0, 1) for side in (-1, 1)]
                )
        with closing(FourServoTrial(original_pair(0)[0], arm=arms)) as classic:
            self.assertIsNone(classic.union_deck)
            self.assertEqual(classic.model.geom("deck_0").size[0], 0.075)

    def test_gentle_and_strong_diagonal_pulses_on_the_same_rig(self):
        layout = pair(0)[0]
        gentle = pulse(layout, pi / 4, 0.025, 1)
        strong = pulse(layout, pi / 4, 0.080, 1)
        for row in (gentle, strong):
            self.assertEqual(row["reason"], "pulse_complete")
            self.assertLess(row["peak_handle_n"], 4)
        self.assertEqual(gentle["end_seated"], 3)
        self.assertEqual(gentle["first_exit_ms"], [None] * 3)
        self.assertIsNone(gentle["wall_ms"])
        self.assertTrue(all(strong["first_exit_ms"]))
        for time in (strong["wall_ms"], strong["ball_pair_ms"]):
            if time is not None:
                self.assertLess(max(strong["first_exit_ms"]), time)

    def test_all_four_can_roll_in_and_hold_without_collisions(self):
        capture = pulse(pair(0)[0], 0, 0.010, 1, pattern="diagonal", ingress=True)
        self.assertEqual(capture["reason"], "success")
        self.assertEqual(capture["hold_ms"], 400)
        self.assertEqual(capture["end_seated"], 4)
        self.assertIsNone(capture["wall_ms"])
        self.assertIsNone(capture["ball_pair_ms"])
