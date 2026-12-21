"""Interventions on Pendulum Dock's 40 ms probe observation."""

import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from examples.pendulum_motion import Policy
from reasoning_bench.policies import load_policy


def side(x):
    rgb = np.full((512, 512, 3), 130, np.uint8)
    rgb[321:334, x - 12 : x + 12] = (176, 26, 16)
    rgb[346:361, 344:348] = (16, 125, 124)
    return rgb


def probe(actor, before=158, now=164, lag=40):
    actor.reset()
    path = [actor.act({"prompt": "Move the orange handle along X from -100 to 85 mm."})]
    path.extend([actor.act({}), actor.act({})])
    path.append(
        actor.act({"side_history_ms": lag, "rgb_side_earlier": side(before), "rgb_side": side(now)})
    )
    return path


class MotionTest(unittest.TestCase):
    def test_change_only_earlier_image(self):
        actor = Policy()
        a = probe(actor, 158, 164)
        self.assertFalse(actor.short)
        b = probe(actor, 150, 164)
        self.assertTrue(actor.short)
        self.assertEqual(a[:3], b[:3])
        self.assertNotEqual(a[3], b[3])

    def test_unavailable_or_frozen_history(self):
        with self.assertRaisesRegex(ValueError, "40 ms"):
            probe(Policy(), lag=None)
        with self.assertRaisesRegex(ValueError, "probe motion"):
            probe(Policy(), 164, 164)
        with self.assertRaisesRegex(ValueError, "probe motion"):
            probe(Policy(), 164, 158)

    def test_camera_shift_cancels_without_a_ruler(self):
        actor = Policy()
        path = probe(actor)
        for offset in range(-4, 5):
            self.assertEqual(path, probe(actor, 158 + offset, 164 + offset))
        self.assertEqual(actor.motion_px, 6)

    def test_short_branch_requires_the_braking_photo(self):
        path = Path(__file__).resolve().parents[1] / "examples/pendulum_motion.py"
        with closing(load_policy(f"{path}:Policy")) as actor:

            def commands(x, shift=0):
                trail = probe(actor, 164 + shift, 178 + shift)
                image = np.roll(side(x), shift, axis=1)
                return trail + [actor.act({"rgb_side": image}), actor.act({})]

            early = commands(340)
            late = commands(342)
            self.assertEqual(early, commands(340, 3))
            self.assertEqual(early[:4], late[:4])
            self.assertNotEqual(early[4:], late[4:])

    def test_reset_forgets_motion_and_brake(self):
        actor = Policy()
        probe(actor, 164, 178)
        actor.act({"rgb_side": side(340)})
        actor.reset()
        self.assertIsNone(actor.motion_px)
        self.assertIsNone(actor.brake_lead)
