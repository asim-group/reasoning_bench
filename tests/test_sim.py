"""Regression tests for the physical executor. No display or model weights needed."""

import unittest

import numpy as np

from linked_mazes.baselines import greedy
from linked_mazes.layout import GOAL, START, Layout, advance, pair, solve
from linked_mazes.scene import SPAN, pose
from linked_mazes.sim import BUDGET, GOALS, Trial


class PhysicsTests(unittest.TestCase):
    def test_reference_uses_servo_and_settles(self):
        for board in pair(0):
            with self.subTest(board=board):
                trial = Trial(board)
                expected = START
                plan = solve(board)
                for char in plan:
                    expected = advance(board, expected, char)
                    self.assertTrue(trial.move(char))
                    self.assertEqual(trial.state, expected)
                    tips = trial.data.geom_xpos[trial.pin_ids]
                    self.assertAlmostEqual(np.linalg.norm(tips[0] - tips[1]), SPAN)
                    self.assertEqual(trial.done, expected == GOAL)
                err = np.linalg.norm(tips[:, :2] - GOALS, axis=1)
                self.assertLessEqual(max(err), 0.0015)
                self.assertGreaterEqual(trial.dwell, 80)
                self.assertEqual(trial.reason, "success")
                self.assertGreater(trial.data.time, len(plan) * 0.24)
                with self.assertRaises(RuntimeError):
                    trial.move("<")

    def test_block_on_only_one_side_then_recover(self):
        edge = frozenset({((0, 2), (1, 2)), ((0, 2), (0, 3))})
        for board, legal in [(Layout(edge, frozenset()), "U"), (Layout(frozenset(), edge), "u")]:
            trial = Trial(board)
            self.assertFalse(trial.move(">"))
            self.assertGreater(trial.peak, 0)
            self.assertFalse(trial.done)
            self.assertEqual(trial.state, START)
            self.assertEqual(trial.result()["blocked_at"], [1])
            np.testing.assert_allclose(trial.data.qpos, pose(START), atol=0.0001)
            self.assertTrue(trial.move(legal))
            self.assertEqual(trial.state, advance(board, START, legal))

    def test_wrong_fork_is_recoverable(self):
        board, _ = pair(0)
        ref = solve(board)
        wrong = "U" if ref[0] == "D" else "D"
        trial = Trial(board)
        self.assertTrue(trial.move(wrong))
        for move in solve(board, trial.state):
            self.assertTrue(trial.move(move))
        self.assertEqual(trial.reason, "success")
        self.assertEqual(len(trial.moves), len(ref) + 2)

    def test_wall_contact_counts_against_budget(self):
        trial = Trial(pair(1)[0])
        with self.assertRaises(ValueError):
            trial.move("jump")
        for _ in range(BUDGET):
            self.assertFalse(trial.move("<"))
        self.assertEqual(trial.reason, "move_budget")
        self.assertEqual(trial.blocked, BUDGET)
        self.assertFalse(trial.result()["success"])

    def test_greedy_tie_break_and_pair(self):
        plans = [greedy(board) for board in pair(0)]
        self.assertTrue(all(plan.startswith("U") for plan in plans))
        self.assertEqual(sum(len(s) == 20 for s in plans), 1)


if __name__ == "__main__":
    unittest.main()
