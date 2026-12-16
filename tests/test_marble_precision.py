"""Verify that precision exits are compulsory, physically narrow and traversable."""

import json
import unittest
from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import pairwise

from marble_maze.control import LIFT, MAX_TILT, MarbleReference, MarbleTrial, handles
from marble_maze.layout import START, Layout, N, cases, pair, solve, xy
from marble_maze.precision import PRECISION_SUITES
from marble_maze.scene import RADIUS, SLOT_WIDTH

from reasoning_bench.robots import select_robot


class PrecisionTests(unittest.TestCase):
    def test_suites_are_disjoint_and_reproducible(self):
        routes = set()
        families = {}
        for split, expected in {
            "dev": "9ca54c9686b81db79752420918c294954fe6f9fd69bc49c940106db2bc817aad",
            "test": "4219c60c50247bba7912eae16894f3f4701bce6f37596237d6e06fc31e3de396",
        }.items():
            suite = cases(split, maze="precision")
            seeds = PRECISION_SUITES[split]
            self.assertEqual(suite, cases("custom", tuple(reversed(seeds)), maze="precision"))
            self.assertTrue(all(a.seed != b.seed for a, b in pairwise(suite)))
            families[split] = {case.family for case in suite}
            rows = []
            for case in suite:
                layout = case.layout
                routes.add(tuple(solve(layout)))
                rows.append([case.id, sorted(layout.edges), layout.pit, sorted(layout.slots)])
            self.assertEqual(
                sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest(), expected
            )
        self.assertEqual(len(routes), 80)
        self.assertTrue(families["dev"].isdisjoint(families["test"]))
        self.assertFalse(any(c.layout.slots for c in cases()))

    def test_overshoot_pockets_and_pit_are_on_the_only_route(self):
        for seed in (*PRECISION_SUITES["dev"], *PRECISION_SUITES["test"], 123456):
            a, b = pair(seed, maze="precision")
            self.assertEqual(a.pit, b.pit)
            self.assertEqual(len(a.edges ^ b.edges), 2)
            self.assertEqual({solve(a)[1], solve(b)[1]}, {(0, 1), (1, 0)})
            for gate in a.edges ^ b.edges:
                self.assertGreaterEqual(min(map(sum, gate)), 5)
            for layout in (a, b):
                self.assertTrue(layout.slots <= layout.edges)
                self.assertEqual(len(layout.edges), N * N - 1)
                degree = Counter(cell for edge in layout.edges for cell in edge)
                self.assertEqual(degree[layout.pit], 1)
                reached = {START}
                while True:
                    more = {
                        cell for edge in layout.edges if reached.intersection(edge) for cell in edge
                    }
                    if more == reached:
                        break
                    reached = more
                self.assertEqual(len(reached), N * N)
                path = solve(layout)
                pockets = []
                for p, q, r in zip(path, path[1:], path[2:]):
                    ahead = 2 * q[0] - p[0], 2 * q[1] - p[1]
                    if ahead != r and tuple(sorted((q, r))) in layout.slots:
                        self.assertIn(tuple(sorted((q, ahead))), layout.edges)
                        pockets.append(ahead)
                self.assertGreaterEqual(len(set(pockets)), 5)
                self.assertIn(layout.pit, pockets)

    def test_same_tilt_clears_a_centred_slot_but_catches_the_offset_ball(self):
        self.assertAlmostEqual(SLOT_WIDTH / 2 - RADIUS, 0.003)
        edge = frozenset({(START, (1, 0))})

        def travel(narrow, offset):
            layout = Layout(edge, slots=edge if narrow else frozenset())
            with closing(MarbleTrial(layout)) as trial:
                trial.data.qpos[8] += offset
                for action, ticks in [
                    (handles(0), 6),
                    (handles(LIFT), 16),
                    (handles(LIFT, pitch=MAX_TILT), 8),
                ]:
                    for _ in range(ticks):
                        trial.step(action)
                return trial.local[0] - xy(START)[0]

        self.assertGreater(travel(False, 0.0095), 0.03)
        self.assertGreater(travel(True, 0), 0.03)
        self.assertLess(travel(True, 0.0095), 0.018)

    def test_reference_brakes_on_a_long_approach_to_the_pit(self):
        layout = pair(3052, maze="precision")[1]
        arm = select_robot("so101", task="marble-maze")[1]
        with closing(MarbleTrial(layout, arm=arm)) as trial:
            policy = MarbleReference(layout)
            while not trial.done:
                trial.step(
                    policy.act(
                        {
                            "grasped": trial.grasped,
                            "proprio": trial.proprio(),
                            "marble": trial.marble(),
                        }
                    )
                )
            self.assertEqual(trial.reason, "success")
