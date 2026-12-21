"""Deflect must infer radial guards and stalling using public observations."""

import os
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from four_marbles.stagger import deflect
from marble_maze.bimanual import TwoArms
from marble_maze.servo import valid_action

from examples.four_deflect import Policy
from examples.servo_marble import HOME
from reasoning_bench.arm import ArmDrive
from reasoning_bench.policies import load_policy
from reasoning_bench.protocol import FOUR_MARBLES, make_trial, observation
from reasoning_bench.robots import select_robot


def public_reset(shields):
    rgb = np.full((640, 640, 3), 205, np.uint8)
    for x, y in ((103, 537), (537, 537), (537, 103)):
        rgb[y - 3 : y + 3, x - 3 : x + 3] = [180, 130, 55]
    points = np.array([[-32, -66], [-64, 52], [46, 72], [76, -32]])
    y, x = np.ogrid[:640, :640]
    for k, g in enumerate(points):
        dx = (x + 0.5 - 320) * 227 / 434 - g[0]
        dy = -(y + 0.5 - 320) * 227 / 434 - g[1]
        rgb[dx**2 + dy**2 <= 12**2] = [12, 130, 117]
        if k in shields:
            c, s = g / np.linalg.norm(g)
            rgb[(abs(c * dx + s * dy + 23) < 2) & (abs(-s * dx + c * dy) < 23)] = [28, 44, 69]
    return {"rgb": rgb, "robot": {"target_rad": HOME.tolist()}, "proprio": [0.0] * 7}


class FourDeflectTests(unittest.TestCase):
    def test_guard_classification_depends_on_backplate_pixels(self):
        actor = Policy()
        for shields in ((), (0, 2), (1, 3)):
            actor.reset()
            obs = public_reset(shields)
            before = obs["rgb"].copy()
            self.assertEqual(actor.act(obs), [1.0, 1.0] + [0.0] * 10)
            np.testing.assert_array_equal(np.flatnonzero(actor.shields), shields)
            np.testing.assert_array_equal(before, obs["rgb"])
        path = Path(__file__).resolve().parents[1] / "examples/four_deflect.py"
        with closing(load_policy(f"{path}:Policy")) as loaded:
            self.assertEqual(loaded.act(public_reset((0, 2))), [1.0, 1.0] + [0.0] * 10)

    def test_only_consecutive_slow_observations_trigger_recovery(self):
        actor = Policy()
        actor.act(public_reset((1, 3)))
        observed = actor.goal.copy()
        observed[1] *= 0.60
        with patch("examples.four_servo.marbles", return_value=observed):
            for _ in range(15):
                actor.steer(None, np.zeros(7))
            self.assertIsNone(actor.recovery_step)
            observed = observed.copy()
            observed[1, 0] += 0.001
        with patch("examples.four_servo.marbles", return_value=observed):
            actor.steer(None, np.zeros(7))
            self.assertEqual(actor.idle, 0)
            for k in range(1, 17):
                actor.step = 100 + k
                actor.steer(None, np.zeros(7))
            self.assertEqual(actor.recovery_step, 116)
            actor.steer(None, np.zeros(7))
            self.assertEqual(actor.route, (1, 1))
            self.assertIn(actor.sign, (-1, 1))
        actor.reset()
        self.assertIsNone(actor.recovery_step)
        self.assertIsNone(actor.route)
        self.assertFalse(actor.shields)

    def test_crowded_guard_releases_toward_open_side(self):
        actor = Policy()
        actor.act(public_reset((1, 3)))
        actor.recovery_step = 100
        g = actor.goal[3]
        n = g / np.linalg.norm(g)
        t = np.array([-n[1], n[0]])
        seen = np.array([*actor.goal[:2], g - 0.006 * t, g + 0.006 * t])
        with patch("examples.four_servo.marbles", return_value=seen):
            for _ in range(5):
                actor.steer(None, np.zeros(7))
            self.assertEqual(actor.attempt, 1)
            np.testing.assert_allclose(actor.heading, n)
            self.assertGreater(actor.release, 0)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_physical_recovery_without_hidden_state_or_ik(self):
        _, arm = select_robot("so101", task=FOUR_MARBLES)
        actor = Policy()
        with (
            patch.object(TwoArms, "command", side_effect=AssertionError("IK")),
            patch.object(TwoArms, "loaded_command", side_effect=AssertionError("IK")),
            patch.object(ArmDrive, "solve_pose", side_effect=AssertionError("IK")),
            closing(
                make_trial(
                    "servo",
                    deflect(0)[0],
                    arm=arm,
                    robot="urdf",
                    task=FOUR_MARBLES,
                    camera_only=True,
                    union_deck=True,
                    ball="diagonal",
                    wrist_sensors=True,
                )
            ) as trial,
        ):
            while not trial.done:
                obs = observation(
                    trial, "servo", "", trial.steps, None, True, task=FOUR_MARBLES, camera_only=True
                )
                action = actor.act(
                    {
                        "rgb": obs["rgb"],
                        "proprio": obs["proprio"],
                        "robot": {"target_rad": obs["robot"]["target_rad"]},
                    }
                )
                self.assertTrue(valid_action(action))
                trial.step(action)
            self.assertEqual(actor.shields, [False, True, False, True])
            self.assertIsNotNone(actor.recovery_step)
            self.assertTrue(actor.pulses)
            self.assertEqual(trial.best_seated, 4)
            self.assertEqual(trial.reason, "success")
