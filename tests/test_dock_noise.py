"""Offline sensor perturbations and the boundary of causal RGB replay."""

import hashlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from examples.pendulum_dock import stroke
from tests.test_pendulum_motion import side
from tools.check_dock_noise import FRAMES, READ_E, Motion, drive, read_episode, sensor

PROMPT = "Move the orange handle along X from -100 to 85 mm."


class NoiseTests(unittest.TestCase):
    def test_linear_area_sampling_and_centered_blur(self):
        x = np.indices((24, 24)).sum(axis=0) % 2
        image = np.repeat((x * 255).astype(np.uint8)[..., None], 3, axis=2)
        original = image.copy()
        np.testing.assert_array_equal(sensor(image, None), original)
        # Half the optical energy maps to sRGB 188, not the mean code 128.
        np.testing.assert_array_equal(sensor(image, None, half=True), np.full_like(image, 188))
        np.testing.assert_array_equal(image, original)
        spot = np.zeros((25, 25, 3), dtype=np.uint8)
        spot[12, 12] = 255
        blur = sensor(spot, None, sigma_px=0.65)
        self.assertTrue(0 < blur[12, 11, 0] < blur[12, 12, 0] < 255)
        np.testing.assert_array_equal(blur, blur[::-1, ::-1])

    def test_flat_field_electron_statistics_and_independent_frames(self):
        image = np.full((96, 96, 3), 128, np.uint8)
        energy = ((128 / 255 + 0.055) / 1.055) ** 2.4
        for white_e in (512, 8192):
            rng = np.random.default_rng(42)
            sample = sensor(image, rng, white_e=white_e)
            repeat = sensor(image, np.random.default_rng(42), white_e=white_e)
            np.testing.assert_array_equal(sample, repeat)
            self.assertFalse(np.array_equal(sample, sensor(image, rng, white_e=white_e)))
            linear = ((sample / 255 + 0.055) / 1.055) ** 2.4
            expected = np.sqrt(white_e * energy + READ_E**2) / white_e
            self.assertAlmostEqual(linear.mean(), energy, delta=0.001)
            self.assertAlmostEqual(linear.std(), expected, delta=0.06 * expected)

    def test_recorded_timing_and_pixels_are_checked(self):
        stream = io.BytesIO()
        Image.fromarray(side(164)).save(stream, "PNG")
        raw = stream.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        record = {
            "task": "pendulum-dock",
            "level": 3,
            "seed": 64,
            "renderer": "mujoco",
            "camera_only": True,
            "interface": "servo",
            "motion_pair": True,
            "step_ms": 2,
            "integration_ms": 0.5,
            "rgb": True,
            "trajectory": [{}] * 6,
            "calls": [{"image_sha256": [digest] * 3, "side_history_ms": 40} for _ in range(6)],
        }
        with TemporaryDirectory() as work:
            folder = Path(work)
            file = folder / "episode.json"
            for step, index in FRAMES:
                (folder / f"observation-{step}-{index}.png").write_bytes(raw)
            file.write_text(json.dumps(record))
            _, frames = read_episode(folder, 64)
            self.assertEqual(len(frames), 3)
            record["calls"][3]["side_history_ms"] = 20
            file.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "timing"):
                read_episode(folder, 64)
            record["calls"][3]["side_history_ms"] = 40
            file.write_text(json.dumps(record))
            (folder / "observation-4-1.png").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "hash"):
                read_episode(folder, 64)

    def test_actor_receives_only_needed_public_views(self):
        class Capture(Motion):
            def act(self, obs):
                seen.append(set(obs))
                return super().act(obs)

        seen = []
        recorded = Motion().path + [stroke(79, 690)]
        actions, row = drive(Capture(), PROMPT, [side(178), side(164), side(340)], recorded)
        self.assertEqual(len(actions), 6)
        self.assertEqual(row["probe"], 14)
        self.assertEqual(
            seen,
            [
                {"prompt"},
                set(),
                set(),
                {"rgb_side", "rgb_side_earlier", "side_history_ms"},
                {"rgb_side"},
                set(),
            ],
        )

    def test_no_counterfactual_brake_photo_after_a_changed_stroke(self):
        recorded = Motion().path + [stroke(85, 810)]
        frames = [side(178), side(164), None]
        actions, row = drive(Motion(), PROMPT, frames, recorded)
        self.assertIsNone(actions)
        self.assertEqual(row["status"], "brake_frame_unavailable")
        # A long-period plan issues its last commands without any more observations.
        actions, row = drive(Motion(), PROMPT, [side(164), side(158), None], recorded)
        self.assertEqual(len(actions), 6)
        self.assertFalse(row["short"])
        actions, row = drive(Motion(), PROMPT, [side(164), side(164), None], recorded)
        self.assertIsNone(actions)
        self.assertEqual(row["status"], "probe_rejected")
