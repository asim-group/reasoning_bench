"""Public SO-101 camera-to-joint policy and direct pickup checks."""

import os
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from marble_maze.bimanual import TwoArms
from marble_maze.layout import pair
from marble_maze.servo import valid_action

from examples.servo_marble import CARRY, HOME, Policy
from reasoning_bench.arm import ArmDrive
from reasoning_bench.policies import PolicyError, load_policy
from reasoning_bench.protocol import MARBLE, make_trial, observation
from reasoning_bench.robots import select_robot
from tests.test_runoff_vision import reset_view


def public_input(rgb, target):
    return {"rgb": rgb, "robot": {"target_rad": target.tolist()}, "proprio": [0.0] * 7}


class ServoPolicyTests(unittest.TestCase):
    def test_path_loader_and_reset(self):
        path = Path(__file__).resolve().parents[1] / "examples/servo_marble.py"
        obs = public_input(reset_view(), HOME)
        with closing(load_policy(f"{path}:Policy")) as actor:
            first = actor.act(obs)
            self.assertEqual(first, [1.0, 1.0] + [0.0] * 10)
            self.assertNotEqual(actor.act(obs), first)
            actor.reset()
            self.assertEqual(actor.act(obs), first)
            with self.assertRaisesRegex(PolicyError, "servo"):
                actor.act(dict(obs, robot={}))

    def test_motion_in_opposite_directions_flips_braking(self):
        def differential_shoulder(shift):
            actor = Policy()
            image = reset_view()
            targets = HOME.copy()
            for _ in range(29):
                action = actor.act(public_input(image, targets))
                self.assertTrue(valid_action(action))
                targets += action[2:]
            np.testing.assert_allclose(targets, CARRY)
            first = actor.act(public_input(image, targets))
            targets += first[2:]
            # Only the marble moves, leaving the measured tilt and joint targets equal.
            image[482:502, 138:158] = 205
            image[482:502, 138 + shift : 158 + shift] = [160, 50, 6]
            action = actor.act(public_input(image, targets))
            self.assertTrue(valid_action(action))
            return action[3] - action[8]

        self.assertLess(differential_shoulder(6), 0)
        self.assertGreater(differential_shoulder(-6), 0)

    def test_stops_on_lost_marble(self):
        image = reset_view()
        actor = Policy()
        for _ in range(29):
            actor.act(public_input(image, HOME))
        image[482:502, 138:158] = 205
        self.assertEqual(actor.act(public_input(image, CARRY)), "stop")

    def check_trial(self, render):
        _, arm = select_robot("so101", task=MARBLE)
        actor = Policy()
        layout = pair(0, maze="runoff")[1]
        with (
            patch.object(TwoArms, "command", side_effect=AssertionError("IK")),
            patch.object(TwoArms, "loaded_command", side_effect=AssertionError("IK")),
            patch.object(ArmDrive, "solve_pose", side_effect=AssertionError("IK")),
            closing(
                make_trial("servo", layout, arm=arm, robot="urdf", task=MARBLE, camera_only=True)
            ) as trial,
        ):
            image = reset_view()
            while not trial.done:
                if render:
                    obs = observation(
                        trial, "servo", "", trial.steps, None, True, task=MARBLE, camera_only=True
                    )
                    self.assertNotIn("marble", obs)
                else:
                    # No graphics context is required for pickup.
                    obs = public_input(image, trial.data.ctrl)
                command = actor.act(obs)
                self.assertTrue(valid_action(command))
                trial.step(command)
                if not render and trial.steps == 29:
                    break
            self.assertTrue(trial.grasped and trial.lifted)
            if render:
                self.assertEqual(trial.reason, "success")
            else:
                self.assertFalse(trial.done)
                self.assertAlmostEqual(trial.proprio()[2], 0.064, delta=0.001)

    def test_direct_pickup_without_ik(self):
        self.check_trial(False)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_closed_loop_runoff_without_ik(self):
        self.check_trial(True)
