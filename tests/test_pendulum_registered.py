"""Image-only alignment of the calibrated Pendulum Dock side camera."""

import io
import os
import unittest
from contextlib import closing
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from balance.arm import BalanceArm
from lab.core import Trial
from lab.experiment import picture
from lab.pads import PadFeedback
from lab.pendulum_dock import Journey, build
from PIL import Image

from examples.pendulum_adaptive import Policy as Original
from examples.pendulum_registered import Policy, Visual, rectify, register
from reasoning_bench.policies import load_policy


def ruler(dx=0.0, dy=0.0, zoom=1.0):
    """Project the 5, 10 and 50 mm divisions with partial pixel coverage."""
    rgb = np.full((512, 512, 3), 156, np.uint8)
    x = np.arange(512)
    y = x[:, None]
    top = 345.5 + dy

    def cover(start, end, indices):
        return np.maximum(0, np.minimum(end, indices + 1) - np.maximum(start, indices))

    spacing = zoom * 256 / np.tan(np.deg2rad(31.5 / 2)) / 855.96
    dark = cover(top - 3.5 * zoom, top, y) + cover(top + 16 * zoom, top + 18.5 * zoom, y)
    opacity = np.broadcast_to(dark, (512, 512)).copy()
    for tick in range(-190, 191, 5):
        h = 13 if tick % 50 == 0 else 8 if tick % 10 == 0 else 4
        center = 256 + dx + tick * spacing
        span = cover(center - 0.625 * spacing, center + 0.625 * spacing, x)
        opacity += span * cover(top, top + h * spacing, y)
    rgb[:] = (156 - 132 * np.minimum(1, opacity[:, :, None])).astype(np.uint8)
    rgb[323:336, 151:177] = [150, 27, 14]
    return rgb


def sequence(actor, frame):
    actor.reset()
    path = [actor.act({"prompt": "Move the orange handle along X from -100 to 85 mm."})]
    for k in range(1, 6):
        path.append(actor.act({"rgb_side": frame} if k == 3 else {}))
    return path


class RegistrationTests(unittest.TestCase):
    def test_integer_translations_are_exact(self):
        image = ruler()
        for x, y in product(range(-3, 4), repeat=2):
            shifted = np.roll(image, (y, x), axis=(0, 1))
            self.assertEqual(register(shifted), (x, y, 1.0))
        x, y = 3, -2
        shifted = np.roll(image, (y, x), axis=(0, 1))
        restored = rectify(shifted, *register(shifted))
        np.testing.assert_array_equal(restored[305:341, 120:210], image[305:341, 120:210])

    def test_spacing_separates_depth_from_lateral_motion(self):
        for dx, dy, zoom in [(-2.7, 0.9, 1.0035), (2.6, -1.7, 0.9972)]:
            x, y, z = register(ruler(dx, dy, zoom))
            self.assertAlmostEqual(x, dx, delta=0.035)
            self.assertAlmostEqual(y, dy, delta=0.17)
            self.assertAlmostEqual(z, zoom, delta=0.00025)

    def test_same_commands_as_original_after_alignment(self):
        image = ruler()
        shifted = np.roll(image, (2, -3), axis=(0, 1))
        raw = shifted.copy()
        expected = sequence(Original(), image)
        path = Path(__file__).resolve().parents[1] / "examples/pendulum_registered.py"
        with closing(load_policy(f"{path}:Policy")) as actor:
            self.assertEqual(sequence(actor, shifted), expected)
            self.assertEqual(sequence(actor, image), expected)
        np.testing.assert_array_equal(shifted, raw)
        actor = Policy()
        sequence(actor, shifted)
        self.assertEqual(actor.registration, (-3, 2, 1.0))
        actor.reset()
        self.assertIsNone(actor.registration)
        self.assertIsNone(actor.estimate_mm)

    def test_missing_ruler_does_not_guess_at_camera_pose(self):
        with self.assertRaisesRegex(ValueError, "ruler"):
            register(np.zeros((512, 512, 3), np.uint8))
        without_ticks = ruler()
        without_ticks[346:361] = 156
        with self.assertRaisesRegex(ValueError, "tick"):
            register(without_ticks)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_physical_camera_translation_with_direct_joints(self):
        design = build("pendulum-dock", 0, 3)
        design.cameras = {
            **design.cameras,
            "side": {**design.cameras["side"], "pos": "-.001 -.751 .104"},
        }
        actor = Policy()
        with (
            closing(Trial(design)) as t,
            patch.object(BalanceArm, "solve", side_effect=AssertionError("online IK")),
        ):
            t.pads = PadFeedback(t.model, t.dt)
            t.on_step = journey = Journey(t, 3, None)
            for k in range(6):
                obs = {"prompt": design.prompt}
                if k == 3:
                    obs["rgb_side"] = np.asarray(Image.open(io.BytesIO(picture(t, "side"))))
                    obs["pad_history"] = t.pads.history.copy()
                t.act(actor.act(obs))
                self.assertFalse(t.error)
            x, y, z = actor.registration
            self.assertAlmostEqual(x, 1.06, delta=0.04)
            self.assertAlmostEqual(y, 2.01, delta=0.2)
            self.assertAlmostEqual(z, 856 / 857, delta=0.00025)
            t._settle(0.25)
            self.assertTrue(t.success())
            self.assertGreaterEqual(journey.hold * t.dt, 0.25)


class VisualTests(unittest.TestCase):
    def test_long_response_requires_only_one_image(self):
        image = ruler()
        self.assertEqual(sequence(Policy(), image), sequence(Visual(), image))

    def test_brake_observation_changes_only_final_two_commands(self):
        actor = Visual()

        def run(marker, shift):
            actor.reset()
            frame = ruler()
            frame[323:336, 151:177] = 156
            frames = {}
            for step, center in [(3, 178), (4, marker)]:
                image = frame.copy()
                image[323:336, center - 13 : center + 13] = [150, 27, 14]
                frames[step] = {"rgb_side": np.roll(image, shift, axis=(0, 1))}
            prompt = "Move the orange handle along X from -100 to 85 mm."
            return [actor.act({"prompt": prompt, **frames.get(k, {})}) for k in range(6)]

        first = run(340, (0, 0))
        second = run(342, (0, 0))
        self.assertEqual(first[:4], second[:4])
        self.assertNotEqual(first[4], second[4])
        self.assertNotEqual(first[5], second[5])
        self.assertEqual(first, run(340, (-2, 3)))
        self.assertEqual(actor.brake_registration, (3, -2, 1.0))
        self.assertIsNotNone(actor.brake_lead)
        actor.reset()
        self.assertIsNone(actor.registration)
        self.assertIsNone(actor.brake_registration)
        self.assertIsNone(actor.brake_lead)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_swap_only_the_brake_photo_for_same_target(self):
        def rollout(seed, replacement=None):
            design = build("pendulum-dock", seed, 3)
            design.cameras = {
                **design.cameras,
                "side": {**design.cameras["side"], "pos": ".002 -.748 .101"},
            }
            actor = Visual()
            with (
                closing(Trial(design)) as t,
                patch.object(BalanceArm, "solve", side_effect=AssertionError("online IK")),
            ):
                t.on_step = journey = Journey(t, 3, None)
                for k in range(6):
                    obs = {"prompt": design.prompt}
                    if k in (3, 4):
                        frame = (
                            replacement
                            if k == 4 and replacement is not None
                            else np.asarray(Image.open(io.BytesIO(picture(t, "side"))))
                        )
                        obs["rgb_side"] = frame
                    t.act(actor.act(obs))
                    self.assertFalse(t.error)
                t._settle(0.25)
                self.assertIsNotNone(actor.brake_lead)
                return frame, bool(t.success() and journey.hold * t.dt >= 0.25)

        a, passed_a = rollout(1)
        b, passed_b = rollout(6)
        self.assertTrue(passed_a and passed_b)
        self.assertFalse(rollout(1, b)[1])
        self.assertFalse(rollout(6, a)[1])
