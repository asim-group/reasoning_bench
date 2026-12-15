"""Reproducibility, pairing and family holdout checks for Linked Mazes v1."""

import json
import unittest
from collections import Counter
from hashlib import sha256
from itertools import pairwise

from linked_mazes.layout import pair, solve
from linked_mazes.suites import SUITES, cases


class SuiteTests(unittest.TestCase):
    def test_frozen_order_and_geometry(self):
        fingerprints = {
            "smoke": "a69601d0fe99ced341551560297f28c2c73102d4dafdc552d2920fb448e784a8",
            "dev": "0991a5eb764f241ed998de984442879c73dcd643851d243072ed6676ef23512e",
            "test": "10a4ff4eaf480ad36b1c5fb5ee9f05d553f1a0a617a97ba461397eff44ead7ac",
        }
        self.assertEqual(SUITES.keys(), fingerprints.keys())
        self.assertEqual(SUITES["smoke"], (0,))
        self.assertLess(set(cases("smoke")), set(cases("dev")))
        for split, expected in fingerprints.items():
            with self.subTest(split=split):
                episodes = cases(split)
                rows = [[c.id, sorted(c.layout.left), sorted(c.layout.right)] for c in episodes]
                data = json.dumps(rows, separators=(",", ":")).encode()
                self.assertEqual(sha256(data).hexdigest(), expected)
                self.assertEqual(episodes, cases("custom", tuple(reversed(SUITES[split]))))

    def test_disjoint_splits(self):
        dev, test = cases("dev"), cases("test")
        self.assertEqual((len(dev), len(test)), (20, 60))
        self.assertEqual(Counter(c.family for c in dev), {"2-5": 10, "3-6": 10})
        self.assertEqual(Counter(c.family for c in test), {"2-6": 20, "3-5": 20, "4-6": 20})
        self.assertTrue(set(SUITES["dev"]).isdisjoint(SUITES["test"]))
        self.assertTrue(set(SUITES["test"]).isdisjoint(range(20)))
        self.assertEqual(len({c.id for c in dev + test}), 80)
        self.assertEqual(len({c.layout.left for c in dev + test}), 40)
        self.assertEqual(len({c.layout.right for c in dev + test}), 80)
        self.assertTrue({solve(c.layout) for c in dev}.isdisjoint(solve(c.layout) for c in test))

    def test_pairing_and_difficulty(self):
        for split in ("dev", "test"):
            episodes = cases(split)
            self.assertTrue(all(a.seed != b.seed for a, b in pairwise(episodes)))
            for seed in SUITES[split]:
                a, b = sorted((c for c in episodes if c.seed == seed), key=lambda c: c.variant)
                self.assertEqual((a.variant, b.variant), ("A", "B"))
                self.assertEqual((a.layout, b.layout), pair(seed))
                self.assertEqual(a.family, b.family)
            for variant in "AB":
                routes = [solve(c.layout) for c in episodes if c.variant == variant]
                unit = len(routes) // 5
                self.assertEqual(Counter(map(len, routes)), {20: 2 * unit, 22: 2 * unit, 24: unit})
                first = Counter(next(m for m in route if m in "UD") for route in routes)
                self.assertEqual(first["U"], first["D"])

    def test_custom_seeds(self):
        self.assertEqual(cases("dev", (0,)), cases("smoke"))
        self.assertEqual({c.seed for c in cases("custom", (22, 23))}, {22, 23})
        with self.assertRaises(ValueError):
            cases("missing")
        for invalid in [(), (3, 3), (-1,), (True,), (1.5,)]:
            with self.assertRaises(ValueError):
                cases("dev", invalid)
