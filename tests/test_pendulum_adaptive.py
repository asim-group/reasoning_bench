"""Sensor interventions for the separately calibrated Pendulum Dock actor."""

import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from examples.pendulum_adaptive import CoarsePads, Policy, measured, timing
from reasoning_bench.policies import load_policy


def probe(lead, loads=None):
    """Produce a synthetic marker with a specified red-channel centroid."""
    rgb = np.full((512, 512, 3), 130, dtype=np.uint8)
    scale = 2 * 856 * np.tan(np.deg2rad(31.5) / 2) / 512
    x = 256 + (lead - 87.89) / scale - 0.5
    k = int(x)
    weight = round((x - k) * 200)
    rgb[322:337, k : k + 2, :] = [25, 25, 25]
    rgb[322:337, k, 0] += 200 - weight
    rgb[322:337, k + 1, 0] += weight
    obs = {"rgb_side": rgb}
    if loads is not None:
        obs["pad_history"] = [{"normal_n": loads}]
    return obs


def sequence(actor, lead, loads=None):
    actor.reset()
    path = [actor.act({"prompt": "Move the orange handle along X from -100 to 85 mm."})]
    for k in range(1, 6):
        path.append(actor.act(probe(lead, loads) if k == 3 else {}))
    return path


class AdaptiveTests(unittest.TestCase):
    def test_long_period_uses_visual_position_alone(self):
        actor = Policy()
        a = sequence(actor, 1.44)
        self.assertFalse(actor.short)
        self.assertAlmostEqual(actor.estimate_mm, 68.2, delta=0.1)
        self.assertEqual(a, sequence(actor, 1.44, [7.8, 8.2]))
        b = sequence(actor, 2.50)
        self.assertEqual(a[:3], b[:3])
        self.assertNotEqual(a[3], b[3])

    def test_quantization_changes_the_short_period_correction(self):
        obs = probe(11.76, [7.829, 8.145])
        lead, depth = measured(obs)
        other, new = measured(obs, coarse=True)
        self.assertEqual(lead, other)
        self.assertLess(depth, 16)
        self.assertGreater(new, 20)
        normal = Policy()
        coarse = CoarsePads()
        a = sequence(normal, 11.76, [7.829, 8.145])
        b = sequence(coarse, 11.76, [7.829, 8.145])
        self.assertTrue(normal.short and coarse.short)
        self.assertEqual(a[:3], b[:3])
        self.assertNotEqual(a[3], b[3])
        self.assertEqual(a[-1], b[-1])
        self.assertEqual(b, sequence(normal, 11.76, [7.8, 8.1]))

    def test_calibrated_durations_fit_the_motor_clock(self):
        for depth in (*range(15, 25), *range(60, 70)):
            for goal in range(60, 106, 5):
                main, offset, brake = timing(depth, goal)
                self.assertEqual((main % 10, brake % 10), (0, 0))
                self.assertLessEqual(main + brake, 960)
                self.assertEqual(offset < 0, depth >= 60)

    def test_usable_by_path_and_rejects_missing_marker(self):
        with self.assertRaisesRegex(ValueError, "marker"):
            measured({"rgb_side": np.zeros((512, 512, 3), dtype=np.uint8)})
        path = Path(__file__).resolve().parents[1] / "examples/pendulum_adaptive.py"
        with closing(load_policy(f"{path}:Policy")) as actor:
            self.assertEqual(sequence(actor, 1.44), sequence(Policy(), 1.44))
