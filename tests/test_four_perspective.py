"""Public perspective observations for Four Marbles on two direct-drive arms."""

import os
import unittest
from contextlib import closing
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
from four_marbles.stagger import pair
from marble_maze.bimanual import TwoArms
from marble_maze.servo import valid_action

from examples.four_perspective import Policy, pockets
from examples.servo_marble import HOME
from reasoning_bench.arm import ArmDrive
from reasoning_bench.policies import load_policy
from reasoning_bench.protocol import FOUR_MARBLES, make_trial, observation
from reasoning_bench.robots import select_robot

INTERIOR = np.array([[-72, -35], [-44, 76], [67, 49], [31, -68]])
CORNERS = np.array([[-90, -90], [-90, 90], [90, 90], [90, -90]])
BALLS = np.array([[-14, -16], [-13, 21], [14, 14], [21, -16]])


def scene(pose, goals=INTERIOR, radius=9, hidden=()):
    """Render plain colored discs with a pinhole camera and a small unknown tray offset."""
    img = np.full((640, 640, 3), 205, np.uint8)
    height, roll, pitch = pose[2:5]
    focal = 320 / np.tan(np.deg2rad(16.25))
    c, s = np.array([720, 269]) / np.hypot(720, 269)

    def disc(x, y, z, r, color):
        # Apply the two tray rotations, then project from the fixed camera.
        depth = z * np.cos(pitch) - x * np.sin(pitch)
        x = x * np.cos(pitch) + z * np.sin(pitch) + 1.2
        y, z = (
            y * np.cos(roll) - depth * np.sin(roll) + 264.3,
            y * np.sin(roll) + depth * np.cos(roll) + 1000 * height - 750,
        )
        scale = focal / (s * y - c * z)
        u, v = 320 + x * scale, 320 - (c * y + s * z) * scale
        side = int(np.ceil(r * scale)) + 1
        a, b = int(u) - side, int(v) - side
        j, i = np.mgrid[b : b + 2 * side + 1, a : a + 2 * side + 1]
        keep = (i + 0.5 - u) ** 2 + (j + 0.5 - v) ** 2 <= (r * scale) ** 2
        img[j[keep], i[keep]] = color

    for k, (x, y) in enumerate(
        [(-113.5, 113.5), (113.5, 113.5), (-113.5, -113.5), (113.5, -113.5)]
    ):
        if k not in hidden:
            disc(x, y, 13.7, 6, (28, 46, 74))
            disc(x, y, 13.7, 2, (176, 122, 55))
    for x, y in goals:
        disc(x, y, 0, radius + 1.5, (180, 118, 39))
        disc(x, y, 0, radius, (12, 133, 126))
    for x, y in BALLS:
        disc(x, y, 6, 6, (218, 70, 12))
    return {"rgb": img, "proprio": pose, "robot": {"target_rad": HOME.tolist()}}


class FourPerspectiveTests(unittest.TestCase):
    def test_tilt_height_and_missing_fasteners(self):
        for hidden in [(), (2,), *combinations(range(4), 2)]:
            with self.subTest(hidden=hidden):
                obs = scene([0, 0, 0.043, 0.028, -0.025, 0, 0], hidden=hidden)
                raw = obs["rgb"].copy()
                actor = Policy()
                self.assertEqual(actor.act(obs), [1.0, 1.0] + [0.0] * 10)
                np.testing.assert_allclose(actor.goal * 1000, INTERIOR, atol=0.65)
                actor.step = 29
                self.assertTrue(valid_action(actor.act(obs)))
                errors = np.linalg.norm(actor.position[:, None] * 1000 - BALLS, axis=2)
                self.assertLess(errors.min(0).max(), 0.8)
                np.testing.assert_array_equal(raw, obs["rgb"])

    def test_supports_both_widths_and_corner_pockets(self):
        actor = Policy()
        for goals, radius, wide in (
            (INTERIOR, 13, True),
            (CORNERS, 9, False),
            (INTERIOR, 9, False),
        ):
            actor.reset()
            obs = scene([0.0] * 7, goals, radius)
            self.assertTrue(valid_action(actor.act(obs)))
            np.testing.assert_allclose(actor.goal * 1000, goals, atol=0.4)
            self.assertEqual(actor.wide, wide)

    def test_lost_visual_reference_stops_actor(self):
        obs = scene([0.0] * 7, hidden=(1, 2, 3))
        with self.assertRaisesRegex(ValueError, "corners"):
            pockets(obs["rgb"], obs["proprio"])
        path = Path(__file__).resolve().parents[1] / "examples/four_perspective.py"
        with closing(load_policy(f"{path}:Policy")) as actor:
            self.assertEqual(actor.act(obs), "stop")
            actor.reset()
            self.assertEqual(actor.act(scene([0.0] * 7, goals=INTERIOR[:-1])), "stop")

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_physical_rollout_without_ik_or_object_telemetry(self):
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
                    camera="perspective",
                    union_deck=True,
                    ball="diagonal",
                )
            ) as trial,
        ):
            while not trial.done:
                obs = observation(
                    trial, "servo", "", trial.steps, None, True, task=FOUR_MARBLES, camera_only=True
                )
                for key in ("marbles", "occupied", "pockets"):
                    self.assertNotIn(key, obs)
                action = actor.act(
                    {
                        "rgb": obs["rgb"],
                        "proprio": obs["proprio"],
                        "robot": {"target_rad": obs["robot"]["target_rad"]},
                    }
                )
                self.assertTrue(valid_action(action))
                trial.step(action)
            self.assertEqual(trial.best_seated, 4)
            self.assertEqual(trial.reason, "success")
