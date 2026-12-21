"""Public-image checks on the inset, staggered four-pocket SO-101 fixture."""

import os
import unittest
from contextlib import closing
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from four_marbles.stagger import pair
from marble_maze.bimanual import TwoArms
from marble_maze.servo import valid_action

from examples.four_shallow import Policy as Metered
from examples.four_stagger import Policy, Unwedge, seats
from examples.servo_marble import CARRY, HOME
from reasoning_bench.arm import ArmDrive
from reasoning_bench.policies import load_policy
from reasoning_bench.protocol import FOUR_MARBLES, make_trial, observation
from reasoning_bench.robots import select_robot

# Pixel centers in the original 640 px camera. Three fasteners remain visible.
POCKETS = [(182, 386), (236, 175), (448, 226), (379, 450)]


def view(pockets=POCKETS):
    rgb = np.full((640, 640, 3), 205, dtype=np.uint8)
    for x, y in ((103, 537), (537, 537), (537, 103)):
        rgb[y - 3 : y + 3, x - 3 : x + 3] = [180, 130, 55]
    rgb[80:115, 80:115] = [185, 140, 50]
    for x, y in pockets:
        rgb[y - 12 : y + 12, x - 12 : x + 12] = [10, 124, 120]
    for x, y in product((298, 342), repeat=2):
        rgb[y - 10 : y + 10, x - 10 : x + 10] = [205, 58, 12]
    return rgb


def public(rgb, target):
    return {"rgb": rgb, "proprio": [0.0] * 7, "robot": {"target_rad": target.tolist()}}


class FourStaggerPolicyTests(unittest.TestCase):
    def test_release_duration_responds_to_observed_separation(self):
        actor = Metered()
        actor.goal = seats(view())
        actor.step = 29
        x, y = actor.goal[3]
        jammed = np.array([*actor.goal[:2], (x - 0.006, y), (x + 0.006, y)])
        readings = np.zeros(7)
        with patch("examples.four_servo.marbles", return_value=jammed) as detect:
            for _ in range(3):
                actor.steer(None, readings)
                self.assertLessEqual(np.linalg.norm(actor.tilt), 0.020 + 1e-12)
                self.assertFalse(actor.pulses)
            actor.steer(None, readings)
            self.assertEqual(actor.pulse, 8)
            separated = jammed.copy()
            separated[2, 0] -= 0.011
            detect.return_value = separated
            actor.steer(None, readings)
            self.assertEqual((actor.pulse, actor.cooldown), (0, 13))
            detect.return_value = jammed
            for _ in range(13):
                actor.steer(None, readings)
            self.assertEqual(len(actor.pulses), 1)
            # The known seat stays latched through cooldown. Three more
            # confirmations at that seat start the longer 11-tick pulse.
            for _ in range(3):
                actor.steer(None, readings)
            self.assertEqual(actor.pulse, 10)
        actor.reset()
        self.assertFalse(actor.attempts.any())
        self.assertFalse(actor.pulses)

    def test_interior_seats_from_pixels(self):
        image = view()
        before = image.copy()
        expected = (np.array(POCKETS) - 320) * np.array([1, -1]) * 0.227 / 434
        np.testing.assert_allclose(seats(image), expected)
        np.testing.assert_array_equal(image, before)
        with self.assertRaisesRegex(ValueError, "pocket"):
            seats(view(POCKETS[:-1]))

    def test_reset_seats_change_steering_at_identical_ball_positions(self):
        def approach(actor, reset):
            target = HOME.copy()
            actor.reset()
            frame = view()
            for step in range(29):
                command = actor.act(public(frame if step else reset, target))
                self.assertTrue(valid_action(command))
                target += command[2:]
            np.testing.assert_allclose(target, CARRY)
            action = actor.act(public(frame, target))
            self.assertTrue(valid_action(action))
            return action[3] - action[8]

        path = Path(__file__).resolve().parents[1] / "examples/four_stagger.py"
        with closing(load_policy(f"{path}:Policy")) as actor:
            # Only the reset image changes. After the lift the current image,
            # measured tilt and motor positions are identical between trials.
            self.assertGreater(approach(actor, view()), 0)
            self.assertLess(approach(actor, view([(640 - x, y) for x, y in POCKETS])), 0)

    def test_sustained_pair_triggers_one_bounded_release(self):
        actor = Unwedge()
        target = HOME.copy()
        frame = view()
        for _ in range(29):
            target += actor.act(public(frame, target))[2:]
        frame[280:360, 280:360] = 205
        x, y = POCKETS[3]
        for u, v in [*POCKETS[:2], (x - 12, y), (x + 12, y)]:
            frame[v - 10 : v + 10, u - 10 : u + 10] = [205, 58, 12]
        for index in range(18):
            last = actor.tilt.copy()
            command = actor.act(public(frame, target))
            self.assertTrue(valid_action(command))
            target += command[2:]
            self.assertLessEqual(np.linalg.norm(actor.tilt - last), 0.0105 + 1e-12)
            self.assertEqual(len(actor.pulses), int(index >= 3))
        step, seat, direction = actor.pulses[0]
        self.assertEqual((step, seat), (32, 3))
        np.testing.assert_allclose(direction, [-1, 0], atol=1e-12)
        actor.reset()
        self.assertFalse(actor.pulses)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_separate_two_balls_across_one_seat(self):
        _, arm = select_robot("so101", task=FOUR_MARBLES)
        layout = pair(0)[0]
        center = np.array(layout.pockets[3])
        delta = np.array([1.0, -1.0]) * (0.0061 / np.sqrt(2))
        marbles = (
            tuple(center - delta),
            layout.pockets[2],
            layout.pockets[0],
            tuple(center + delta),
        )
        for actor in (Policy(), Unwedge()):
            with closing(
                make_trial(
                    "servo",
                    replace(layout, marbles=marbles),
                    arm=arm,
                    robot="urdf",
                    task=FOUR_MARBLES,
                    camera_only=True,
                    union_deck=True,
                    ball="diagonal",
                )
            ) as trial:
                # This diagnostic starts on the actual seats, outside the
                # normal starting distribution. Both actors get 160 commands.
                while not trial.done and trial.steps < 160:
                    obs = observation(
                        trial,
                        "servo",
                        "",
                        trial.steps,
                        None,
                        True,
                        task=FOUR_MARBLES,
                        camera_only=True,
                    )
                    trial.step(actor.act(obs))
                if isinstance(actor, Unwedge):
                    self.assertTrue(actor.pulses)
                    self.assertEqual(trial.reason, "success")
                else:
                    self.assertFalse(trial.done)
                    self.assertEqual(trial.best_seated, 2)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_four_seats_without_ik_or_object_telemetry(self):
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
                    union_deck=True,
                )
            ) as trial,
        ):
            while not trial.done:
                obs = observation(
                    trial, "servo", "", trial.steps, None, True, task=FOUR_MARBLES, camera_only=True
                )
                for key in ("marbles", "occupied", "pockets"):
                    self.assertNotIn(key, obs)
                command = actor.act(obs)
                self.assertTrue(valid_action(command))
                trial.step(command)
            self.assertEqual(trial.best_seated, 4)
            self.assertEqual(trial.reason, "success")
