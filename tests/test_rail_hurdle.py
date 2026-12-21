"""The load, including its outboard corner, must pass over the raised strip."""

import json
import unittest
from math import cos, radians, sin

import numpy as np
from lab.cli import _logs, _summary
from lab.experiment import run
from lab.rail_hurdle import SEEDS, clearance, position
from lab.rail_shuttle import insert
from lab.reversing_rail import build

from tools.audit_rail_hurdle import TRIALS, commands


class HurdleTests(unittest.TestCase):
    def test_strip_clips_the_rotated_rectangle(self):
        self.assertIsNone(clearance(0, 0, 41))
        self.assertEqual(clearance(41, 0, 41), -1)
        self.assertEqual(clearance(27.5, 0, 41), -1)
        for a in map(radians, (-30, 30)):
            # Centre the lower edge over the obstacle. Its lowest point
            # inside the strip is at an edge of the strip, not at a corner.
            x = 41 + 84 * sin(a)
            self.assertAlmostEqual(
                clearance(x, a, 41), 83 - 84 * cos(a) - 1.5 * abs(sin(a) / cos(a))
            )
            self.assertAlmostEqual(clearance(82 - x, -a, 41), clearance(x, a, 41))
            self.assertIsNone(clearance(x + 120, a, 41))

    def test_same_visible_obstacle_for_both_loads(self):
        for s in SEEDS[::2]:
            self.assertEqual(position(s), position(s + 1))
            self.assertEqual(insert(s), insert(64 if 132 <= s < 140 else s - 64))
            if 132 <= s < 140:
                self.assertEqual(insert(s + 1), insert(65))
                self.assertEqual(build(128, 3).prompt, build(s, 3).prompt)
            a, b = build(s, 3), build(s + 1, 3)
            self.assertEqual(a.world, b.world)
            self.assertNotEqual(a.tendons, b.tendons)
            self.assertEqual(a.prompt, b.prompt)
        rows = list(_logs(TRIALS / "rail-hurdle-001").values())
        with self.assertRaisesRegex(ValueError, "separately"):
            _summary([rows[0], dict(rows[1], seed=64)])

    def test_clean_passage_and_collision_before_delivery(self):
        row = _logs(TRIALS / "rail-hurdle-001")["reversing-rail-0128"]
        path = commands(row)
        ordinary = json.loads(
            (TRIALS / "rail-shuttle-001/reversing-rail-0064/episode.json").read_bytes()
        )
        bad = run(
            "reversing-rail",
            128,
            3,
            interface="servo",
            actions=[t["action"] for t in ordinary["trajectory"]],
        )
        self.assertEqual(bad["reason"], "hurdle_contact")
        self.assertFalse(bad["journey"]["hurdle_crossed"])
        good = run("reversing-rail", 128, 3, interface="servo", actions=path)
        self.assertTrue(good["success"])
        self.assertTrue(good["journey"]["index_visited"])
        self.assertTrue(good["journey"]["hurdle_crossed"])
        self.assertGreater(good["journey"]["min_gap_mm"], 1)
        self.assertLess(good["journey"]["min_gap_mm"], 2)
        self.assertGreaterEqual(good["journey"]["longest_hold_ms"], 250)
        self.assertFalse(good["physics"]["external"])
        np.testing.assert_allclose(good["journey"]["peak_swing_deg"], 32.39, atol=0.2)
