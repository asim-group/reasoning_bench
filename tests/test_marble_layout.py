"""Verify physical cell conventions, detours and family separation."""

import json
import unittest
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import pairwise

from marble_maze.layout import GOAL, PITCH, START, SUITES, Layout, N, cases, pair, solve, xy


class MarbleLayoutTests(unittest.TestCase):
    def test_board_coordinates(self):
        self.assertEqual(N, 6)
        self.assertEqual(PITCH, 0.036)
        self.assertEqual(xy(START), (-0.09, -0.09))
        self.assertEqual(xy(GOAL), (0.09, 0.09))
        with self.assertRaises(ValueError):
            solve(Layout(frozenset()))

    def test_tree_and_fork(self):
        for seed in range(100):
            a, b = pair(seed)
            self.assertEqual(a.pit, b.pit)
            self.assertEqual(len(a.edges ^ b.edges), 2)
            for edge in a.edges ^ b.edges:
                self.assertGreaterEqual(min(map(sum, edge)), 5)
                self.assertNotIn(GOAL, edge)
            self.assertEqual({solve(a)[1], solve(b)[1]}, {(0, 1), (1, 0)})
            self.assertEqual(len(solve(a)), len(solve(b)))
            for layout in (a, b):
                neighbors = defaultdict(set)
                for p, q in layout.edges:
                    self.assertLess(p, q)
                    self.assertEqual(abs(p[0] - q[0]) + abs(p[1] - q[1]), 1)
                    for x, y in (p, q):
                        self.assertTrue(0 <= x < N and 0 <= y < N)
                    neighbors[p].add(q)
                    neighbors[q].add(p)
                visited = {START}
                todo = [START]
                while todo:
                    new = neighbors[todo.pop()] - visited
                    todo.extend(new)
                    visited.update(new)
                # Connectivity and V-1 edges guarantee a unique simple solution.
                self.assertEqual(len(visited), N * N)
                self.assertEqual(len(layout.edges), N * N - 1)
                self.assertEqual(len(neighbors[layout.pit]), 1)
                path = solve(layout)
                self.assertEqual((path[0], path[-1]), (START, GOAL))
                self.assertNotIn(layout.pit, path)
                self.assertIn(len(path) - 1, (12, 14, 16))
                directions = []
                for p, q in pairwise(path):
                    self.assertIn(q, neighbors[p])
                    directions.append((q[0] - p[0], q[1] - p[1]))
                self.assertGreaterEqual(sum(u != v for u, v in pairwise(directions)), 7)
                self.assertTrue(any(sum(step) < 0 for step in directions))

    def test_frozen_suites(self):
        self.assertEqual([c.id for c in cases()], ["mm-0000-A", "mm-0000-B"])
        dev, test = cases("dev"), cases("test")
        self.assertLess(set(cases()), set(dev))
        self.assertEqual((len(dev), len(test)), (20, 60))
        self.assertEqual(len({c.id for c in dev + test}), 80)
        self.assertEqual(len({tuple(solve(c.layout)) for c in dev + test}), 80)
        self.assertTrue({c.family for c in dev}.isdisjoint(c.family for c in test))
        for split, expected in {
            "dev": "d81b4b82a8e7b1bf9ab13838cdb88812f7b678f6941bdf1ebf755306328f8f50",
            "test": "8eb4079789ccb318134163e3677dde4c6d497926bf42f4b809c2bddf0d05b181",
        }.items():
            episodes = cases(split)
            rows = [[c.id, sorted(c.layout.edges), c.layout.pit] for c in episodes]
            data = json.dumps(rows, separators=(",", ":")).encode()
            self.assertEqual(sha256(data).hexdigest(), expected)
            self.assertEqual(episodes, cases("custom", tuple(reversed(SUITES[split]))))
            self.assertTrue(all(a.seed != b.seed for a, b in pairwise(episodes)))
            for variant in "AB":
                paths = [solve(c.layout) for c in episodes if c.variant == variant]
                n = len(paths) // 5
                self.assertEqual(Counter(len(p) - 1 for p in paths), {12: n, 14: 2 * n, 16: 2 * n})
                first = Counter(p[1] for p in paths)
                self.assertEqual(first[0, 1], first[1, 0])

    def test_custom_seeds(self):
        with self.assertRaises(ValueError):
            cases("missing")
        for seeds in ((), (-1,), (1, 1), (1.0,), (False,)):
            with self.assertRaises(ValueError):
                cases("smoke", seeds)
