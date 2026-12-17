"""Headless Marble Maze rollouts using the five bimanual policy controls."""

import unittest

import numpy as np
from marble_maze.control import BUDGET, LIFT, MAX_TILT, MarbleReference, MarbleTrial, handles
from marble_maze.layout import GOAL, PITCH, START, Layout, cases, pair, xy
from marble_maze.scene import PIT_HALF, RADIUS, WALL

from reasoning_bench.presets import PRESETS
from reasoning_bench.robots import select_robot

PICK_UP = handles(0)
RAISE = handles(LIFT)
RIGHT = handles(LIFT, pitch=MAX_TILT)


def observe(trial):
    return {"grasped": trial.grasped, "proprio": trial.proprio(), "marble": trial.marble()}


class MarbleControlTests(unittest.TestCase):
    def test_reference_reduces_tilt_when_loaded_arms_lose_height(self):
        reference = MarbleReference(pair(0)[0])
        obs = {"grasped": True, "proprio": [LIFT] * 3, "marble": [*xy(START), 0, 0]}
        full = np.asarray(reference.act(obs))
        obs["proprio"][2] = 0.058
        gentle = np.asarray(reference.act(obs))
        np.testing.assert_allclose(gentle - RAISE, (full - RAISE) / 2)
        obs["proprio"][2] = 0.050
        self.assertEqual(reference.act(obs), RAISE)

    def test_visual_covers_leave_physics_unchanged(self):
        layout = pair(0)[0]
        reference = MarbleReference(layout)
        modes = ("none", "simple", "partial", "medium", "hard")
        trials = [MarbleTrial(layout, occlusion=mode) for mode in modes]
        clear, *masked = trials
        for trial in trials:
            self.addCleanup(trial.close)
        self.assertEqual(len({t.scene_hash for t in trials}), len(modes))
        for covered in masked:
            plate = covered.model.geom("cover_0")
            self.assertEqual(plate.bodyid[0], covered.board)
            self.assertEqual(plate.contype[0], 0)
            self.assertEqual(plate.conaffinity[0], 0)
        while not clear.done:
            action = reference.act(observe(clear))
            for trial in trials:
                trial.step(action)
            for covered in masked:
                np.testing.assert_array_equal(covered.data.qpos, clear.data.qpos)
                np.testing.assert_array_equal(covered.data.qvel, clear.data.qvel)
        self.assertEqual(clear.reason, "success")
        for covered in masked:
            expected = {**clear.result(), "scene_sha256": covered.scene_hash}
            self.assertEqual(covered.result(), expected)

    def test_only_untimed_demo_can_cross_600_actions(self):
        layout = pair(0)[1]
        scored = MarbleTrial(layout)
        demo = MarbleTrial(layout, step_limit=None)
        self.addCleanup(scored.close)
        self.addCleanup(demo.close)
        for _ in range(BUDGET):
            for trial in (scored, demo):
                trial.step([0, 0, -1, -1, 0])
        self.assertEqual(scored.reason, "control_budget")
        self.assertEqual(scored.result()["time_s"], 30.0)
        self.assertFalse(demo.done)
        np.testing.assert_array_equal(scored.data.qpos, demo.data.qpos)
        reference = MarbleReference(layout)
        for _ in range(BUDGET):
            demo.step(reference.act(observe(demo)))
            if demo.done:
                break
        self.assertEqual(demo.reason, "success")
        self.assertEqual(demo.dwell, 400)
        self.assertGreater(demo.data.time, 30)

    def test_untimed_demo_still_ends_on_release(self):
        demo = MarbleTrial(pair(0)[0], step_limit=None)
        self.addCleanup(demo.close)
        for _ in range(12):
            demo.step(PICK_UP)
            if demo.grasped:
                break
        self.assertTrue(demo.grasped)
        demo.step([-1, 1, -1, -1, 0])
        self.assertEqual(demo.reason, "released")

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
            if trial.proprio()[2] > 0.06:
                break
        self.assertTrue(trial.lifted)
        self.assertGreater(trial.proprio()[2], 0.06)
        return trial

    def test_virtual_grip_requires_proximity_and_closure(self):
        trial = MarbleTrial(pair(0)[0])
        self.addCleanup(trial.close)
        obs = observe(trial)
        np.testing.assert_allclose(obs["proprio"], [0.032, 0.032, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(obs["marble"], [*xy(START), 0, 0])
        obs["proprio"][1] = obs["marble"][0] = 100
        self.assertNotEqual(obs, observe(trial))
        # A close command at a distance cannot pick up the tray.
        for _ in range(8):
            trial.step([1, 1, 1, 1, 1])
        self.assertFalse(trial.grasped)
        self.assertGreater(min(trial.proprio()[:2]), 0.06)
        np.testing.assert_allclose(trial.proprio()[2:5], 0, atol=0.0001)
        # Bring both open grippers down, then close them at the handles.
        for _ in range(15):
            trial.step([0, 0, -1, -1, 0])
        np.testing.assert_allclose(trial.proprio()[:2], 0, atol=0.001)
        self.assertFalse(trial.grasped)
        self.assertTrue(trial.data.eq_active[trial.stand])
        self.assertFalse(any(trial.data.eq_active[trial.grips]))
        trial.step(PICK_UP)
        self.assertTrue(trial.grasped)
        self.assertTrue(all(trial.data.eq_active[trial.grips]))
        self.assertFalse(trial.data.eq_active[trial.stand])
        self.assertFalse(trial.lifted)

    def test_one_grip_cannot_lift_tray(self):
        for grips in ([1, 0], [0, 1]):
            with self.subTest(grips=grips):
                trial = MarbleTrial(pair(0)[0])
                self.addCleanup(trial.close)
                for _ in range(10):
                    trial.step([*grips, -1, -1, 0])
                for _ in range(15):
                    trial.step([*grips, *RAISE[2:]])
                np.testing.assert_array_equal(trial.data.eq_active[trial.grips], grips)
                self.assertTrue(trial.data.eq_active[trial.stand])
                self.assertFalse(trial.grasped)
                self.assertFalse(trial.lifted)
                self.assertAlmostEqual(trial.proprio()[2], 0, delta=0.0001)
                trial.step(PICK_UP)
                self.assertTrue(trial.grasped)
                self.assertFalse(trial.data.eq_active[trial.stand])

    def test_release_and_lowering_are_distinct_failures(self):
        for index in (0, 1):
            with self.subTest(release=index):
                trial = self.raised_trial(pair(0)[0])
                release = RAISE.copy()
                release[index] = -1
                trial.step(release)
                self.assertEqual(trial.reason, "released")
                self.assertFalse(trial.grasped)
                self.assertFalse(trial.data.eq_active[trial.grips[index]])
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
        self.assertLess(trial.proprio()[2], 0.035)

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
            [0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [[0, 0, 0, 0, 0]],
            [True, 0, 0, 0, 0],
            [0, "0", 0, 0, 0],
            [1.01, 0, 0, 0, 0],
            [0, -1.01, 0, 0, 0],
            [0, 0, np.nan, 0, 0],
            [0, 0, 0, -np.inf, 0],
            [0, 0, 0, 0, 1.01],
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
            trial.step(handles(LIFT, roll=-MAX_TILT))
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
            trial.step(handles(LIFT, roll=MAX_TILT))
            if np.linalg.norm(trial.marble()[2:]) >= 0.015:
                break
        self.assertGreaterEqual(np.linalg.norm(trial.marble()[2:]), 0.015)
        self.assertLess(trial.result()["goal_error_mm"], 8)
        self.assertEqual(trial.result()["dwell_ms"], 0)
        self.assertFalse(trial.done)

    def test_arm_presets_solve_smoke_pair(self):
        arms = {**PRESETS, "so101": select_robot("so101", task="marble-maze")[1]}
        for name, spec in arms.items():
            for case in cases("smoke"):
                with self.subTest(robot=name, case=case.id):
                    trial = MarbleTrial(case.layout, arm=spec)
                    self.addCleanup(trial.close)
                    reference = MarbleReference(case.layout)
                    initial_joints = trial.drive.joint_state(trial.data)["qpos"]
                    while not trial.done:
                        trial.step(reference.act(observe(trial)))
                    result = trial.result()
                    self.assertTrue(result["success"], result)
                    self.assertTrue(result["grasped"] and result["lifted"])
                    final_joints = trial.drive.joint_state(trial.data)["qpos"]
                    dofs = len(spec["home"])
                    self.assertEqual(len(initial_joints), 2 * dofs)
                    for start in (0, dofs):
                        arm = slice(start, start + dofs)
                        self.assertFalse(np.allclose(initial_joints[arm], final_joints[arm]))
                    self.assertLessEqual(result["steps"], BUDGET)
                    self.assertGreaterEqual(trial.proprio()[2], 0.04)
                    self.assertEqual(result["dwell_ms"], 400)
                    self.assertLessEqual(np.linalg.norm(trial.local[:2] - xy(GOAL)), 0.008)
                    self.assertLess(np.linalg.norm(trial.marble()[2:]), 0.015)


if __name__ == "__main__":
    unittest.main()
