"""Headless Marble Maze rollouts. All motions use the four policy controls."""

import unittest

import numpy as np

from linked_mazes.presets import PRESETS
from marble_maze.control import BUDGET, MarbleReference, MarbleTrial
from marble_maze.layout import GOAL, PITCH, START, Layout, cases, pair, xy
from marble_maze.scene import PIT_HALF, RADIUS, WALL

PICK_UP = [1, -1, 0, 0]
RAISE = [1, 1, 0, 0]
RIGHT = [1, 1, 0, 1]


def observe(trial):
    return {"grasped": trial.grasped, "proprio": trial.proprio(), "marble": trial.marble()}


class MarbleControlTests(unittest.TestCase):
    def raised_trial(self, layout):
        trial = MarbleTrial(layout)
        self.addCleanup(trial.close)
        for _ in range(12):
            trial.step(PICK_UP)
            if trial.grasped:
                break
        self.assertTrue(trial.grasped)
        for _ in range(20):
            trial.step(RAISE)
            if trial.proprio()[1] > 0.06:
                break
        self.assertTrue(trial.lifted)
        self.assertGreater(trial.proprio()[1], 0.06)
        return trial

    def test_virtual_grip_requires_proximity_and_closure(self):
        trial = MarbleTrial(pair(0)[0])
        self.addCleanup(trial.close)
        obs = observe(trial)
        np.testing.assert_allclose(obs["proprio"], [0.032, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(obs["marble"], [*xy(START), 0, 0])
        obs["proprio"][1] = obs["marble"][0] = 100
        self.assertNotEqual(obs, observe(trial))
        # A close command at a distance cannot pick up the tray.
        for _ in range(8):
            trial.step([1, 1, 1, 1])
        self.assertFalse(trial.grasped)
        self.assertGreater(trial.proprio()[0], 0.06)
        np.testing.assert_allclose(trial.proprio()[1:4], 0, atol=0.0001)
        # Bring the open tool down, then close it at the handle.
        for _ in range(15):
            trial.step([0, -1, 0, 0])
        self.assertLess(abs(trial.proprio()[0]), 0.001)
        self.assertFalse(trial.grasped)
        self.assertTrue(trial.data.eq_active[trial.stand])
        self.assertFalse(trial.data.eq_active[trial.grip])
        trial.step(PICK_UP)
        self.assertTrue(trial.grasped)
        self.assertTrue(trial.data.eq_active[trial.grip])
        self.assertFalse(trial.data.eq_active[trial.stand])
        self.assertFalse(trial.lifted)

    def test_release_and_lowering_are_distinct_failures(self):
        trial = self.raised_trial(pair(0)[0])
        trial.step([-1, 1, 0, 0])
        self.assertEqual(trial.reason, "released")
        self.assertFalse(trial.grasped)
        self.assertFalse(trial.data.eq_active[trial.grip])
        self.assertFalse(trial.result()["success"])
        with self.assertRaises(RuntimeError):
            trial.step(RAISE)
        trial = self.raised_trial(pair(0)[0])
        for _ in range(12):
            trial.step(PICK_UP)
            if trial.done:
                break
        self.assertEqual(trial.reason, "lowered")
        self.assertTrue(trial.grasped)
        self.assertLess(trial.proprio()[1], 0.035)

    def test_same_tilt_rolls_through_open_pit_or_stops_at_closed_wall(self):
        pit = (1, 0)
        opened = self.raised_trial(Layout(frozenset({(START, pit)}), pit))
        closed = self.raised_trial(Layout(frozenset(), pit))
        stop_x = xy(START)[0] + (PITCH - WALL) / 2 - RADIUS
        for _ in range(15):
            if not opened.done:
                opened.step(RIGHT)
            closed.step(RIGHT)
            self.assertLessEqual(closed.marble()[0], stop_x + 0.0005)
        self.assertEqual(opened.reason, "fell_through")
        self.assertFalse(opened.result()["success"])
        self.assertLess(max(abs(opened.local[:2] - xy(pit))), PIT_HALF)
        self.assertLess(opened.local[2], -0.003)
        self.assertEqual(opened.data.ncon, 0)
        self.assertFalse(closed.done)
        self.assertAlmostEqual(closed.marble()[0], stop_x, delta=0.0001)
        self.assertAlmostEqual(closed.local[2], RADIUS, delta=0.0001)
        self.assertGreater(closed.result()["contact_steps"], 0)
        self.assertGreater(closed.result()["peak_force_n"], 0)
        d = closed.data
        board = d.body("carriage")
        local = board.xmat.reshape(3, 3).T @ (d.body("ball").xpos - board.xpos)
        np.testing.assert_allclose(local[:2], closed.marble()[:2], atol=1e-8)

    def test_invalid_actions_leave_physics_untouched(self):
        trial = MarbleTrial(pair(0)[0])
        self.addCleanup(trial.close)
        initial = observe(trial)
        for bad in (
            None,
            "raise",
            [1, 1, 0],
            [0, 0, 0, 0, 0],
            [[0, 0, 0, 0]],
            [True, 0, 0, 0],
            [0, "0", 0, 0],
            [1.01, 0, 0, 0],
            [0, -1.01, 0, 0],
            [0, 0, np.nan, 0],
            [0, 0, 0, -np.inf],
        ):
            with self.subTest(action=bad), self.assertRaises(ValueError):
                trial.step(bad)
        self.assertEqual(trial.steps, 0)
        self.assertEqual(trial.data.time, 0)
        self.assertEqual(observe(trial), initial)
        self.assertFalse(trial.done)

    def test_negative_roll_moves_up_over_unbroken_deck(self):
        trial = self.raised_trial(Layout(frozenset({(START, (0, 1))})))
        for _ in range(12):
            trial.step([1, 1, -1, 0])
        self.assertFalse(trial.done)
        self.assertGreater(trial.marble()[1], xy((0, 1))[1])
        self.assertAlmostEqual(trial.local[2], RADIUS, delta=0.0001)

    def test_speed_resets_dwell_even_inside_goal(self):
        layout = pair(0)[0]
        trial = MarbleTrial(layout)
        self.addCleanup(trial.close)
        reference = MarbleReference(layout)
        while not trial.done and trial.dwell < 100:
            trial.step(reference.act(observe(trial)))
        self.assertFalse(trial.done)
        self.assertGreaterEqual(trial.dwell, 100)
        # Roll away before the 400 ms hold finishes. The ball first exceeds
        # the speed limit while its center is still within the spatial tolerance.
        for _ in range(4):
            trial.step([1, 1, 1, 0])
            if np.linalg.norm(trial.marble()[2:]) >= 0.015:
                break
        self.assertGreaterEqual(np.linalg.norm(trial.marble()[2:]), 0.015)
        self.assertLess(trial.result()["goal_error_mm"], 8)
        self.assertEqual(trial.result()["dwell_ms"], 0)
        self.assertFalse(trial.done)

    def test_both_arm_presets_solve_smoke_pair(self):
        for name in ("g1", "taku"):
            for case in cases("smoke"):
                with self.subTest(robot=name, case=case.id):
                    trial = MarbleTrial(case.layout, arm=PRESETS[name])
                    self.addCleanup(trial.close)
                    reference = MarbleReference(case.layout)
                    initial_joints = trial.data.qpos[-7:].copy()
                    while not trial.done:
                        trial.step(reference.act(observe(trial)))
                    result = trial.result()
                    self.assertTrue(result["success"], result)
                    self.assertTrue(result["grasped"] and result["lifted"])
                    self.assertFalse(np.allclose(initial_joints, trial.data.qpos[-7:]))
                    self.assertLessEqual(result["steps"], BUDGET)
                    self.assertGreaterEqual(trial.proprio()[1], 0.04)
                    self.assertEqual(result["dwell_ms"], 400)
                    self.assertLessEqual(np.linalg.norm(trial.local[:2] - xy(GOAL)), 0.008)
                    self.assertLess(np.linalg.norm(trial.marble()[2:]), 0.015)


if __name__ == "__main__":
    unittest.main()
