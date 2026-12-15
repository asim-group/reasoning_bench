"""Headless tests of the continuous carriage dynamics and verifier."""

import unittest

import numpy as np

from linked_mazes.control import (
    CONTROL_BUDGET,
    CONTROL_HZ,
    MAX_RATE,
    ContinuousReference,
    ContinuousTrial,
)
from linked_mazes.layout import START, Layout, pair, solve
from linked_mazes.scene import PIN, PITCH, WALL, pose
from linked_mazes.sim import GOALS, Trial

HOLD = [0.0, 0.0, 0.0]
FORWARD = [1.0, 0.0, 0.0]


def corridor():
    edges = frozenset(((x, 2), (x + 1, 2)) for x in range(6))
    return ContinuousTrial(Layout(edges, edges))


class ContinuousTests(unittest.TestCase):
    def test_fractional_rates_and_measurement(self):
        board = pair(0)[0]
        times = []
        trial = ContinuousTrial(board, on_frame=lambda t: times.append(t.data.time))
        self.assertEqual(trial.scene_hash, Trial(board).scene_hash)
        p = trial.proprio()
        self.assertEqual(p, pose(START).tolist() + HOLD)
        p[0] = 100
        self.assertNotEqual(p, trial.proprio())
        action = [0.05, 0.25, 0.125]
        trial.step(action)
        target = pose(START) + np.multiply(action, MAX_RATE) / CONTROL_HZ
        np.testing.assert_allclose(trial.data.ctrl, target, atol=1e-12)
        measured = trial.proprio()
        self.assertTrue(np.all(pose(START) < measured[:3]))
        self.assertTrue(np.all(measured[:3] < target))
        np.testing.assert_array_equal(measured[3:], trial.data.qvel)
        for _ in range(3):
            trial.step(HOLD)
        np.testing.assert_allclose(times, np.arange(1, 6) / 25)
        np.testing.assert_allclose(trial.data.qpos, target, atol=1e-6)
        trial.close()

    def test_invalid_actions_do_not_advance(self):
        trial = ContinuousTrial(pair(0)[0])
        for bad in (
            None,
            ">",
            [],
            [0, 0],
            [[0, 0, 0]],
            [0, 0, 0, 0],
            ["0", 0, 0],
            [True, 0, 0],
            [1.001, 0, 0],
            [-1.001, 0, 0],
            [0, np.nan, 0],
            [0, 0, np.inf],
        ):
            with self.subTest(action=bad), self.assertRaises(ValueError):
                trial.step(bad)
        self.assertEqual(trial.steps, 0)
        self.assertEqual(trial.data.time, 0)
        self.assertFalse(trial.done)

    def test_wall_stops_pins_until_policy_backs_away(self):
        trial = ContinuousTrial(pair(0)[0])
        wall_stop = pose(START)[0] + PITCH / 2 - WALL / 2 - PIN
        for _ in range(15):
            trial.step(FORWARD)
            self.assertLessEqual(trial.proprio()[0], wall_stop + 0.0005)
        trial.step(HOLD)
        self.assertFalse(trial.done)
        self.assertAlmostEqual(trial.proprio()[0], wall_stop, delta=0.0001)
        self.assertGreater(trial.result()["contact_steps"], 0)
        self.assertGreater(trial.result()["peak_force_n"], 0)
        for _ in range(2):
            trial.step([-1, 0, 0])
        self.assertLess(trial.proprio()[0], wall_stop - 0.001)
        self.assertEqual(trial.data.ncon, 0)

    def test_both_pins_and_dwell_required(self):
        trial = corridor()
        for _ in range(23):
            trial.step(FORWARD)
        # Rotate about the left pin, leaving only it at its goal.
        trial.step([1, 0.45, 0.015 * CONTROL_HZ / MAX_RATE[2]])
        for _ in range(4):
            trial.step(HOLD)
        left, right = trial.result()["goal_errors_mm"]
        self.assertLess(left, 1.5)
        self.assertGreater(right, 1.5)
        self.assertEqual(trial.dwell, 0)
        self.assertFalse(trial.done)
        trial.step([0, -0.45, -0.015 * CONTROL_HZ / MAX_RATE[2]])
        trial.step(HOLD)
        self.assertFalse(trial.done)
        for _ in range(3):
            if not trial.done:
                trial.step(HOLD)
        self.assertEqual(trial.reason, "success")
        self.assertEqual(trial.dwell, 80)
        with self.assertRaises(RuntimeError):
            trial.step(HOLD)

    def test_faults_cannot_skip_a_wall(self):
        # Inject invalid initial states directly. Policies only receive a detached list.
        board = pair(0)[0]
        trial = ContinuousTrial(board)
        trial.data.qpos[0] += 0.006
        trial.step(HOLD)
        self.assertEqual(trial.reason, "contact_limit")
        self.assertGreater(trial.result()["max_penetration_mm"], 0.5)
        trial = ContinuousTrial(board)
        trial.data.qvel[0] = 100.0
        trial.step(HOLD)
        self.assertEqual(trial.reason, "motion_limit")
        self.assertEqual(trial.result()["time_s"], 0.001)
        self.assertFalse(trial.result()["success"])

    def test_budget(self):
        trial = ContinuousTrial(pair(0)[0])
        for _ in range(CONTROL_BUDGET):
            trial.step(HOLD)
        self.assertEqual(trial.reason, "control_budget")
        self.assertEqual(trial.result()["time_s"], CONTROL_BUDGET / CONTROL_HZ)
        self.assertEqual(trial.result()["steps"], CONTROL_BUDGET)
        self.assertFalse(trial.result()["success"])

    def test_reference_handles_both_variants_and_all_plan_lengths(self):
        lengths = set()
        for seed in (0, 1, 43):
            for variant, board in enumerate(pair(seed)):
                with self.subTest(seed=seed, variant=variant):
                    lengths.add(len(solve(board)))
                    trial = ContinuousTrial(board)
                    reference = ContinuousReference(board)
                    while not trial.done:
                        trial.step(reference.act({"proprio": trial.proprio()}))
                    result = trial.result()
                    self.assertTrue(result["success"], result)
                    self.assertLess(result["steps"], CONTROL_BUDGET)
                    self.assertEqual(result["contact_steps"], 0)
                    ids = [trial.model.geom(f"pin_{side}").id for side in ("left", "right")]
                    errors = np.linalg.norm(trial.data.geom_xpos[ids, :2] - GOALS, axis=1)
                    np.testing.assert_allclose(result["goal_errors_mm"], errors * 1000, atol=5e-5)
                    trial.close()
        self.assertEqual(lengths, {20, 22, 24})


if __name__ == "__main__":
    unittest.main()
