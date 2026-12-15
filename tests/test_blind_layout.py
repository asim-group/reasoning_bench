"""Verify key positions, rank changes, split balance and reproducible ordering."""

import json
import unittest
from collections import Counter
from hashlib import sha256
from itertools import pairwise

from blind_keys.layout import SUITES, cases, pair, xy


class BlindKeysLayoutTests(unittest.TestCase):
    def test_positions(self):
        expected = [(x, y) for y in (-0.019, 0.019) for x in (-0.035, 0.0, 0.035)]
        self.assertEqual(list(map(xy, range(6))), expected)
        for bad in (-1, 6, 1.5, True):
            with self.assertRaises(ValueError):
                xy(bad)

    def test_pair_assigns_every_key_a_new_rank(self):
        for seed in range(250):
            a, b = pair(seed)
            self.assertEqual(pair(seed), (a, b))
            for layout in (a, b):
                self.assertEqual(sorted(layout.order), list(range(6)))
            for first, second in zip(a.order, b.order, strict=True):
                self.assertNotEqual(first, second)
            changes = [
                sum(xy(i)[1] != xy(j)[1] for i, j in pairwise(layout.order)) for layout in (a, b)
            ]
            self.assertEqual(*changes)

    def test_unique_balanced_suites(self):
        dev, test = cases("dev"), cases("test")
        self.assertEqual([c.id for c in cases()], ["bk-0000-A", "bk-0000-B"])
        self.assertLess(set(cases()), set(dev))
        self.assertEqual((len(dev), len(test)), (20, 60))
        self.assertEqual(len({c.id for c in dev + test}), 80)
        self.assertEqual(len({c.layout.order for c in dev + test}), 80)
        self.assertEqual(Counter(c.family for c in dev), {"rows-2": 10, "rows-4": 10})
        self.assertEqual(
            Counter(c.family for c in test), {"rows-1": 20, "rows-3": 20, "rows-5": 20}
        )
        for rank in range(6):
            dev_counts = Counter(c.layout.order[rank] for c in dev)
            test_counts = Counter(c.layout.order[rank] for c in test)
            for key in range(6):
                self.assertIn(dev_counts[key], (3, 4))
                self.assertEqual(test_counts[key], 10)

    def test_reproducibility(self):
        fingerprints = {
            "dev": "458c7c23efdc1a5680690eb7d1057f989916f2c7fde22042eac07f28bae9c017",
            "test": "f8abf3b6f58af85e78e89d7c20f4febc159417ea1c1486a2f2e1ca36966e33f6",
        }
        for split, expected in fingerprints.items():
            episodes = cases(split)
            self.assertEqual(episodes, cases("custom", tuple(reversed(SUITES[split]))))
            self.assertTrue(all(a.seed != b.seed for a, b in pairwise(episodes)))
            rows = [[c.id, c.layout.order] for c in episodes]
            data = json.dumps(rows, separators=(",", ":")).encode()
            self.assertEqual(sha256(data).hexdigest(), expected)
        with self.assertRaises(ValueError):
            cases("missing")
        for invalid in [(), (2, 2), (-1,), (1.0,), (False,)]:
            with self.assertRaises(ValueError):
                cases("smoke", invalid)
