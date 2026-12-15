"""Overhead mask geometry and blind probing checks without rendering."""

import unittest
from itertools import pairwise

from linked_mazes.covers import Probe, make_covers
from linked_mazes.layout import GOAL, START, advance, pair
from linked_mazes.scene import PITCH, SPAN, walls
from linked_mazes.suites import cases


class CoverTests(unittest.TestCase):
    def test_fixed_footprints_and_clear_goals(self):
        self.assertEqual(make_covers(None, "none"), [])
        with self.assertRaises(ValueError):
            make_covers(None, "automatic")
        for mode in ("partial", "hard"):
            plates = make_covers(None, mode)
            for case in cases("dev") + cases("test"):
                self.assertEqual(make_covers(case.layout, mode), plates)
            for center in (-SPAN / 2, SPAN / 2):
                self.assertTrue(any(abs(x - center) < 3 * PITCH for x, *_ in plates))
                for target in (center - 3 * PITCH, center + 3 * PITCH):
                    for x, y, a, b in plates:
                        self.assertTrue(abs(target - x) > a + 0.006 or abs(y) > b + 0.006)

    def test_hard_masks_all_potential_gates(self):
        plates = make_covers(None, "hard")
        for (x, y), (a, b) in walls(frozenset()):
            if x < PITCH or x > 3 * PITCH or abs(y) > 2 * PITCH:
                continue
            x += SPAN / 2
            # Cut each wall at all mask boundaries. Each resulting rectangle
            # lies either entirely under a plate or entirely outside it.
            xs, ys = {x - a, x + a}, {y - b, y + b}
            for cx, cy, dx, dy in plates:
                xs.update(u for u in (cx - dx, cx + dx) if x - a < u < x + a)
                ys.update(v for v in (cy - dy, cy + dy) if y - b < v < y + b)
            for lo, hi in pairwise(sorted(xs)):
                for bottom, top in pairwise(sorted(ys)):
                    self.assertTrue(
                        any(
                            abs((lo + hi) / 2 - cx) <= dx + 1e-12
                            and abs((bottom + top) / 2 - cy) <= dy + 1e-12
                            for cx, cy, dx, dy in plates
                        )
                    )

    def test_map_free_feedback_and_reset(self):
        probe = Probe()
        solved = 0
        for case in cases("dev"):
            state, moved = START, None
            blocked = set()
            for _ in range(48):
                action = probe.act({"state": list(state), "moved": moved})
                self.assertNotIn((state, action), blocked)
                nxt = advance(case.layout, state, action)
                moved = nxt is not None
                if not moved:
                    blocked.add((state, action))
                else:
                    state = nxt
                if state == GOAL:
                    solved += 1
                    break
        self.assertGreater(solved, 0)
        first = {"state": START, "moved": None}
        self.assertEqual(probe.act(first), Probe().act(first))

    def test_pair_has_identical_start_observations(self):
        a, b = pair(0)
        self.assertEqual(make_covers(a, "hard"), make_covers(b, "hard"))
        probe = Probe()
        self.assertEqual(probe.act({"state": GOAL, "moved": True}), "stop")
