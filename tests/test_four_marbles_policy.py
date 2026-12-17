"""Public-feedback control of the four rolling marbles."""

import unittest

import numpy as np
from four_marbles.layout import BUDGET, DWELL_MS, cases
from four_marbles.predict import FourMarblesPolicy
from marble_maze.control import LIFT, handles

from reasoning_bench.protocol import FOUR_MARBLES, TASKS
from reasoning_bench.robots import select_robot
from reasoning_bench.runner import episode


class FourMarblesPolicyTests(unittest.TestCase):
    def test_brake_for_fast_approach_and_leave_seated_marbles_alone(self):
        pockets = [[-0.092, -0.092], [-0.092, 0.092], [0.092, 0.092], [0.092, -0.092]]
        obs = {
            "grasped": True,
            "proprio": [LIFT, LIFT, LIFT, 0, 0, 0, 0],
            "pockets": pockets,
            "occupied": [True, True, False, True],
            "marbles": [[*pockets[i], 0, 0] for i in (0, 3, 1)] + [[0.065, 0.092, 0, 0]],
        }
        approach = FourMarblesPolicy().act(obs)
        self.assertGreater(approach[3], approach[2])
        obs["marbles"][-1][2] = 0.12
        brake = FourMarblesPolicy().act(obs)
        self.assertLess(brake[3], brake[2])
        obs["marbles"][-1] = [*pockets[2], 0, 0]
        obs["occupied"][2] = True
        self.assertEqual(FourMarblesPolicy().act(obs), handles(LIFT))

    def test_pickup_and_resume_from_rest(self):
        policy = FourMarblesPolicy()
        self.assertEqual(policy.act({"grasped": False}), handles(0))
        self.assertEqual(policy.act({"grasped": True, "proprio": [0, 0, 0.03]}), handles(LIFT))

    def test_so101_seats_all_four_on_both_smoke_layouts(self):
        robot, arm = select_robot("so101", task=FOUR_MARBLES)
        for case in cases("smoke"):
            with self.subTest(case=case.id):
                row = episode(
                    case,
                    "continuous",
                    TASKS[FOUR_MARBLES].prompt,
                    False,
                    FourMarblesPolicy().act,
                    task=FOUR_MARBLES,
                    robot=robot,
                    arm=arm,
                )
                self.assertEqual(row["reason"], "success")
                self.assertEqual(row["seated"], 4)
                self.assertGreaterEqual(row["dwell_ms"], DWELL_MS)
                self.assertLessEqual(row["steps"], BUDGET)
                actions = np.asarray(row["actions"])
                self.assertTrue(np.all(actions[:, :2] == 1))
                self.assertTrue(np.all(np.abs(actions) <= 1))
