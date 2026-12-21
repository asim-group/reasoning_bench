"""Public image intervention and direct Panda control for Pendulum Dock."""

import io
import os
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from balance.arm import BalanceArm
from lab.core import Trial
from lab.experiment import picture
from lab.pendulum_dock import Journey, build
from PIL import Image

from examples.pendulum_dock import AlwaysLong, AlwaysShort, Inverted, Policy, tip_x_mm
from reasoning_bench.policies import load_policy

PROMPT = "Move the orange handle along X from -100 to 85 mm."


def image(x):
    rgb = np.full((512, 512, 3), 138, np.uint8)
    rgb[323:336, x - 13 : x + 13] = [150, 27, 14]
    rgb[323:336, x - 1 : x + 1] = [231, 223, 191]
    # The orange handle is outside the measurement strip.
    rgb[192:236, 149:177] = [215, 85, 5]
    return rgb


def stroke_sequence(actor, frame, prompt=PROMPT):
    actor.reset()
    seq = []
    for i in range(6):
        obs = {"prompt": prompt}
        if i == 3:
            obs.update(rgb_side=frame, tip_mm=[-87.89, 150, 143])
        action = actor.act(obs)
        if len(action) != 9 or not np.isfinite(action).all():
            raise AssertionError("Expected seven joints, aperture, duration")
        seq.append(action)
    return seq


class PendulumPolicyTests(unittest.TestCase):
    def test_only_the_post_probe_image_switches_profiles(self):
        path = Path(__file__).resolve().parents[1] / "examples/pendulum_dock.py"
        with closing(load_policy(f"{path}:Policy")) as actor:
            slow = stroke_sequence(actor, image(164))
            fast = stroke_sequence(actor, image(178))
        self.assertEqual(slow[:3], fast[:3])
        self.assertNotEqual(slow[3:5], fast[3:5])
        self.assertEqual(slow[-1], fast[-1])
        self.assertEqual(slow, stroke_sequence(AlwaysLong(), None))
        self.assertEqual(fast, stroke_sequence(AlwaysShort(), None))
        self.assertEqual(fast, stroke_sequence(Inverted(), image(164)))
        self.assertEqual(slow, stroke_sequence(Inverted(), image(178)))

    def test_missing_band_cannot_silently_select_a_profile(self):
        with self.assertRaisesRegex(ValueError, "band"):
            tip_x_mm(np.zeros((512, 512, 3), np.uint8))
        with self.assertRaisesRegex(ValueError, "side"):
            stroke_sequence(Policy(), None)

    def test_target_moves_the_terminal_pose_but_leaves_the_probe_unchanged(self):
        actor = Policy()
        a = stroke_sequence(actor, image(164))
        b = stroke_sequence(actor, image(164), PROMPT.replace("85 mm", "65 mm"))
        self.assertEqual(a[:3], b[:3])
        self.assertNotEqual(a[-1][:7], b[-1][:7])
        self.assertEqual(a[-1][-2:], b[-1][-2:])

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_real_probe_and_crossed_frame_on_the_calibrated_pair(self):
        def rollout(seed, replacement=None):
            actor = Policy()
            with (
                closing(Trial(build("pendulum-dock", seed, 3))) as t,
                patch.object(BalanceArm, "solve", side_effect=AssertionError("online IK")),
            ):
                t.on_step = journey = Journey(t, 3, None)
                for k in range(6):
                    obs = {"prompt": t.design.prompt}
                    if k == 3:
                        frame = (
                            replacement
                            if replacement is not None
                            else np.asarray(Image.open(io.BytesIO(picture(t, "side"))))
                        )
                        obs.update(
                            rgb_side=frame, tip_mm=(1000 * t.arm.tip(t.data)).round(2).tolist()
                        )
                    t.act(actor.act(obs))
                    self.assertFalse(t.error)
                t._settle(0.25)
                passes = bool(t.success() and journey.grasp and journey.hold * t.dt >= 0.25)
                return frame, passes

        a, ok_a = rollout(0)
        b, ok_b = rollout(1)
        self.assertTrue(ok_a and ok_b)
        self.assertFalse(rollout(0, b)[1])
        self.assertFalse(rollout(1, a)[1])
