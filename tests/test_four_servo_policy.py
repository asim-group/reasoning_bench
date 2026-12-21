"""Public-image checks for direct SO-101 control on Four Marbles."""

import os
import unittest
from contextlib import closing
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from four_marbles.layout import pair
from marble_maze.bimanual import TwoArms
from marble_maze.servo import valid_action

from examples.four_rail import three_corners
from examples.four_servo import Policy, marbles, sockets
from examples.servo_marble import CARRY, HOME
from reasoning_bench.arm import ArmDrive
from reasoning_bench.policies import PolicyError, load_policy
from reasoning_bench.protocol import FOUR_MARBLES, make_trial, observation
from reasoning_bench.robots import select_robot


def image(points):
    """The detector sees a calibrated tray, no numeric positions."""
    rgb = np.full((640, 640, 3), 205, dtype=np.uint8)
    for x, y in product((103, 537), repeat=2):
        rgb[y - 3 : y + 3, x - 3 : x + 3] = [180, 130, 45]
    for x, y in product((144, 496), repeat=2):
        rgb[y - 12 : y + 13, x - 12 : x + 13] = [10, 168, 155]
    for x, y in points:
        dy, dx = np.ogrid[-11:12, -11:12]
        rgb[y - 11 : y + 12, x - 11 : x + 12][dx**2 + dy**2 <= 121] = [215, 54, 6]
    return rgb


def public(rgb, target):
    return {"rgb": rgb, "robot": {"target_rad": target.tolist()}, "proprio": [0.0] * 7}


class FourServoPolicyTests(unittest.TestCase):
    def test_detector_separates_touching_silhouettes(self):
        points = list(product((308, 330), repeat=2))
        rgb = image(points)
        target = np.array([[-92, -92], [-92, 92], [92, 92], [92, -92]])
        np.testing.assert_allclose(sockets(rgb) * 1000, target, atol=0.4)
        balls = marbles(rgb, np.zeros(2))
        pixels = balls * [217 / 0.1135, -217 / 0.1135] + 319.5
        self.assertCountEqual([tuple(p) for p in np.rint(pixels)], points)
        self.assertIsNone(marbles(image(points[:3]), np.zeros(2)))

    def test_path_loader_and_reset(self):
        path = Path(__file__).resolve().parents[1] / "examples/four_servo.py"
        obs = public(image([]), HOME)
        with closing(load_policy(f"{path}:Policy")) as actor:
            first = actor.act(obs)
            self.assertEqual(first, [1.0, 1.0] + [0.0] * 10)
            self.assertNotEqual(first, actor.act(obs))
            actor.reset()
            self.assertEqual(actor.act(obs), first)
            with self.assertRaisesRegex(PolicyError, "servo"):
                actor.act(dict(obs, robot={}))

    def test_motion_changes_command_at_identical_final_frame(self):
        def approach(start):
            actor = Policy()
            fixed = [(144, 144), (144, 496), (496, 144)]
            previous = image([*fixed, (start, 496)])
            reset = image(list(product((300, 340), repeat=2)))
            target = HOME.copy()
            for _ in range(29):
                action = actor.act(public(reset, target))
                self.assertTrue(valid_action(action))
                target += action[2:]
            np.testing.assert_allclose(target, CARRY)
            first = actor.act(public(previous, target))
            target += first[2:]
            action = actor.act(public(image([*fixed, (478, 496)]), target))
            self.assertTrue(valid_action(action))
            self.assertEqual(actor.count, 3)
            self.assertEqual(actor.act(public(image(fixed), target)), "stop")
            return target, action[3] - action[8]

        approaching, brake = approach(474)
        departing, accelerate = approach(482)
        np.testing.assert_allclose(approaching, departing)
        self.assertLess(brake, 0)
        self.assertGreater(accelerate, 0)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_public_camera_trial_without_ik(self):
        _, arm = select_robot("so101", task=FOUR_MARBLES)
        actor = Policy()
        with (
            patch.object(TwoArms, "command", side_effect=AssertionError("IK")),
            patch.object(TwoArms, "loaded_command", side_effect=AssertionError("IK")),
            patch.object(ArmDrive, "solve_pose", side_effect=AssertionError("IK")),
            closing(
                make_trial(
                    "servo",
                    pair(0)[0],
                    arm=arm,
                    robot="urdf",
                    task=FOUR_MARBLES,
                    camera_only=True,
                )
            ) as trial,
        ):
            while not trial.done:
                obs = observation(
                    trial, "servo", "", trial.steps, None, True, task=FOUR_MARBLES, camera_only=True
                )
                for key in ("marbles", "occupied", "pockets"):
                    self.assertNotIn(key, obs)
                action = actor.act(obs)
                self.assertTrue(valid_action(action))
                trial.step(action)
            self.assertEqual(trial.best_seated, 4)
            self.assertEqual(trial.reason, "success")

    def test_registration_with_the_upper_left_corner_hidden(self):
        points = list(product((300, 340), repeat=2))
        rgb = image(points)
        blocked = rgb.copy()
        blocked[80:115, 80:115] = [180, 130, 45]
        before = blocked.copy()
        center, transform = three_corners(blocked)
        np.testing.assert_allclose(center, [320, 320])
        np.testing.assert_allclose(transform @ [434, 0], [0.227, 0])
        np.testing.assert_allclose(transform @ [0, -434], [0, 0.227])
        np.testing.assert_array_equal(before, blocked)
        blocked[80:115, 520:555] = 30
        with self.assertRaisesRegex(ValueError, "fastener"):
            three_corners(blocked)

    def test_rail_policy_changes_only_optical_registration(self):
        path = Path(__file__).resolve().parents[1] / "examples/four_rail.py"
        standard = Policy()
        target = HOME.copy()
        with closing(load_policy(f"{path}:Policy")) as visible:
            for k in range(34):
                shift = max(0, k - 28)
                rgb = image([(x + shift, y) for x, y in product((300, 340), repeat=2)])
                blocked = rgb.copy()
                blocked[80:115, 80:115] = [180, 130, 45]
                expected = standard.act(public(rgb, target))
                command = visible.act(public(blocked, target))
                np.testing.assert_allclose(command, expected, atol=1e-12)
                target += command[2:]
