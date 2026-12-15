"""Discrete invariants of the paired task, independent of the physics engine."""

import unittest
from collections import defaultdict, deque

from linked_mazes.layout import GOAL, MOVES, START, H, Layout, W, advance, pair, solve


def solo_distances(edges):
    """Shortest distances to the goal when a single pin can move freely."""
    neighbors = defaultdict(list)
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    goal = GOAL[:2]
    distance = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for nxt in neighbors[cell]:
            if nxt not in distance:
                distance[nxt] = distance[cell] + 1
                queue.append(nxt)
    return distance


class LayoutTests(unittest.TestCase):
    def test_motion_and_blocking(self):
        blank = frozenset()
        horizontal = frozenset({((0, 2), (1, 2))})
        vertical = frozenset({((0, 2), (0, 3))})
        for board in (Layout(blank, horizontal), Layout(horizontal, blank)):
            self.assertIsNone(advance(board, START, ">"))
        board = Layout(horizontal | vertical, horizontal | vertical)
        self.assertEqual(advance(board, START, "U"), (0, 3, 2))
        self.assertEqual(advance(board, START, "u"), (0, 2, 3))
        self.assertEqual(advance(board, START, ">"), (1, 2, 2))
        self.assertIsNone(advance(board, (0, 3, 2), ">"))
        self.assertIsNone(solve(board))
        self.assertEqual(solve(board, GOAL), "")
        with self.assertRaises(ValueError):
            advance(board, START, "UD")

    def test_seed_and_wall_swap(self):
        samples = [pair(seed) for seed in range(100)]
        self.assertGreater(len(set(samples)), 90)
        for seed, (a, b) in enumerate(samples):
            with self.subTest(seed=seed):
                self.assertEqual(pair(seed), (a, b))
                self.assertEqual(a.left, b.left)
                self.assertEqual(len(a.right - b.right), 1)
                self.assertEqual(len(b.right - a.right), 1)
                for edge in a.right ^ b.right:
                    self.assertGreaterEqual(min(cell[0] for cell in edge), 4)
                for edges in (a.left, a.right, b.right):
                    self.assertEqual(len(solo_distances(edges)), W * H)
                    for p, q in edges:
                        self.assertLess(p, q)
                        self.assertEqual(abs(p[0] - q[0]) + abs(p[1] - q[1]), 1)
                        for x, y in (p, q):
                            self.assertTrue(0 <= x < W and 0 <= y < H)

    def test_coupled_fork_and_solutions(self):
        inverse = dict(zip("><UDud", "<>DUdu"))
        for seed in range(100):
            with self.subTest(seed=seed):
                choices = []
                lengths = []
                for board in pair(seed):
                    left = solo_distances(board.left)
                    right = solo_distances(board.right)
                    self.assertEqual(left[0, 1], left[0, 3])
                    route = solve(board)
                    self.assertIsNotNone(route)
                    self.assertEqual(route.count("<"), 1)
                    self.assertEqual(len(route), left[0, 2] + right[0, 2] - 8)
                    lengths.append(len(route))
                    # Either pin may move first. Before the first horizontal
                    # action, the left and right vertical actions commute.
                    choice = next(move for move in route if move in "UD")
                    choices.append(choice)
                    wrong = "D" if choice == "U" else "U"
                    detour = solve(board, advance(board, START, wrong))
                    self.assertEqual(1 + len(detour), len(route) + 2)
                    state = START
                    for move in route:
                        self.assertIn(move, MOVES)
                        nxt = advance(board, state, move)
                        self.assertIsNotNone(nxt)
                        self.assertEqual(advance(board, nxt, inverse[move]), state)
                        state = nxt
                    self.assertEqual(state, GOAL)
                self.assertNotEqual(*choices)
                self.assertEqual(*lengths)


if __name__ == "__main__":
    unittest.main()
