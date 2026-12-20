"""Public RGB perspective recovery and end-to-end SO-101 control."""

import os
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from marble_maze.bimanual import TwoArms
from marble_maze.layout import pair
from marble_maze.servo import valid_action

from examples.perspective_marble import CORNERS, Policy
from examples.servo_marble import HOME
from reasoning_bench.arm import ArmDrive
from reasoning_bench.policies import load_policy
from reasoning_bench.protocol import MARBLE, make_trial, observation
from reasoning_bench.robots import select_robot


def synthetic_view(angle=18, depth=760):
    """Project an open floor and orange ball with analytically known camera pitch."""
    pitch = np.deg2rad(angle)
    f = 320 / np.tan(np.deg2rad(32.5) / 2)

    def center(x, y, z):
        d = depth + np.sin(pitch) * y - np.cos(pitch) * z
        u = 320 + f * x / d
        v = 320 - f * (np.cos(pitch) * y + np.sin(pitch) * z) / d
        return round(u), round(v)

    rgb = np.full((640, 640, 3), 200, dtype=np.uint8)
    for x, y in CORNERS:
        u, v = center(x, y, 13.7)
        rgb[v - 8 : v + 8, u - 8 : u + 8] = (32, 50, 68)
        rgb[v - 2 : v + 2, u - 2 : u + 2] = (177, 122, 55)
    u, v = center(-90, -90, 6)
    rgb[v - 7 : v + 7, u - 7 : u + 7] = (210, 66, 8)
    return rgb


class PerspectivePolicyTests(unittest.TestCase):
    def test_corrects_marble_height_and_refits_pose(self):
        actor = Policy()
        for angle, depth in ((18, 760), (23, 730)):
            image = synthetic_view(angle, depth)
            pos = actor.tracker.observe(image, None)
            np.testing.assert_allclose(pos, [-0.09, -0.09], atol=0.0008)

    def test_path_loader_and_missing_corners(self):
        path = Path(__file__).resolve().parents[1] / "examples/perspective_marble.py"
        obs = {"rgb": synthetic_view(), "robot": {"target_rad": HOME.tolist()}}
        with closing(load_policy(f"{path}:Policy")) as actor:
            self.assertEqual(actor.act(obs), [1, 1] + [0] * 10)
            actor.reset()
            obs["rgb"][:280, :280] = 200
            self.assertEqual(actor.act(obs), "stop")
        self.assertIsNone(Policy().tracker.observe(obs["rgb"], None))

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_closed_loop_without_ik(self):
        _, arm = select_robot("so101", task=MARBLE)
        actor = Policy()
        layout = pair(0, maze="runoff")[0]
        with (
            patch.object(TwoArms, "command", side_effect=AssertionError("IK")),
            patch.object(TwoArms, "loaded_command", side_effect=AssertionError("IK")),
            patch.object(ArmDrive, "solve_pose", side_effect=AssertionError("IK")),
            closing(
                make_trial(
                    "servo",
                    layout,
                    arm=arm,
                    robot="urdf",
                    task=MARBLE,
                    camera_only=True,
                    camera="perspective",
                )
            ) as trial,
        ):
            while not trial.done:
                obs = observation(
                    trial, "servo", "", trial.steps, None, True, task=MARBLE, camera_only=True
                )
                self.assertNotIn("marble", obs)
                command = actor.act({k: obs[k] for k in ("rgb", "robot", "proprio")})
                self.assertTrue(valid_action(command))
                trial.step(command)
            self.assertEqual(trial.reason, "success")
