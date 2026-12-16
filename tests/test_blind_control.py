"""Blind Keys dynamics and channel isolation. No graphics context required."""

import unittest

import mujoco as mj
import numpy as np
from blind_keys.control import AUDIO_HZ, BUDGET, KeyOracle, KeyTrial, Sense
from blind_keys.layout import pair, xy

from reasoning_bench.presets import PRESETS


class KeyControlTests(unittest.TestCase):
    def run_policy(self, layout, policy, arm=None, sensors="both"):
        trial = KeyTrial(layout, arm=arm, sensors=sensors)
        self.addCleanup(trial.close)
        initial = trial.proprio()
        for step in range(BUDGET):
            obs = {"step": step, "proprio": trial.proprio(), **trial.readings()}
            trial.step(policy.act(obs))
            self.assertEqual(trial.proprio(), initial)
            if trial.done:
                break
        self.assertTrue(trial.done)
        return trial.result()

    def test_force_is_measured_during_travel(self):
        samples = []

        def capture(t):
            force = np.zeros(6)
            total = 0.0
            for index in range(t.data.ncon):
                mj.mj_contactForce(t.model, t.data, index, force)
                total += force[0]
            samples.append((t.data.qpos.copy(), total))

        trial = KeyTrial(pair(0)[0], on_frame=capture)
        self.addCleanup(trial.close)
        self.assertEqual(trial.readings(), {"touch": [], "audio": []})
        trial.step("tap 2")
        self.assertEqual(len(samples), 25)
        # 400 ms from the start is sample 200 of the 1 kHz press trace.
        pose, force = samples[9]
        self.assertGreater(force, 0.5)
        self.assertLess(pose[2], -0.001)
        np.testing.assert_allclose(pose[6:8], xy(2), atol=0.0001)
        self.assertAlmostEqual(trial.readings()["touch"][199], force)
        self.assertEqual(len(trial.readings()["touch"]), 400)
        self.assertEqual(len(trial.readings()["audio"]), AUDIO_HZ // 5)
        self.assertLessEqual(max(map(abs, trial.readings()["audio"])), 1.0)
        self.assertEqual(trial.data.ncon, 0)
        np.testing.assert_allclose(trial.data.qpos[:6], np.zeros(6), atol=1e-8)
        self.assertEqual(trial.proprio(), [0, 0, 0.012, 0, 0, 0])
        self.assertAlmostEqual(trial.data.time, 1.0)

    def test_channels_and_reset(self):
        a, b = pair(0)
        for sensors, channels in [
            ("both", {"touch", "audio"}),
            ("touch", {"touch"}),
            ("audio", {"audio"}),
            ("none", set()),
        ]:
            with self.subTest(sensors=sensors):
                trials = [KeyTrial(layout, sensors=sensors) for layout in (a, b)]
                for trial in trials:
                    self.addCleanup(trial.close)
                    self.assertEqual(set(trial.readings()), channels)
                    trial.step("tap 0")
                    self.assertEqual(set(trial.readings()), channels)
                    for channel in channels:
                        feedback = trial.readings()
                        feedback[channel].clear()
                        self.assertTrue(trial.readings()[channel])
                self.assertEqual(trials[0].proprio(), trials[1].proprio())
                self.assertEqual(trials[0].readings() != trials[1].readings(), bool(channels))
        with self.assertRaises(ValueError):
            KeyTrial(a, sensors="labels")

    def test_sense_with_single_channels_and_arms(self):
        a, b = pair(0)
        for board, sensors, robot in [
            (a, "touch", "carriage"),
            (b, "audio", "carriage"),
            (b, "audio", "panda"),
            (b, "touch", "taku"),
            (a, "touch", "panda"),
        ]:
            with self.subTest(robot=robot, sensors=sensors):
                result = self.run_policy(board, Sense(), PRESETS.get(robot), sensors)
                self.assertTrue(result["success"], result)
                self.assertEqual(result["correct_prefix"], 6)
                self.assertEqual(result["probes"], 6)
                self.assertAlmostEqual(result["time_s"], 12.0)
                self.assertGreater(result["peak_force_n"], 1.0)

    def test_oracle_and_fixed_fallback(self):
        for layout in pair(0):
            oracle = self.run_policy(layout, KeyOracle(layout), sensors="none")
            self.assertTrue(oracle["success"])
            self.assertEqual(oracle["probes"], 0)
            self.assertAlmostEqual(oracle["time_s"], 6.0)
            blind = self.run_policy(layout, Sense(), sensors="none")
            self.assertFalse(blind["success"])
            self.assertEqual(blind["reason"], "wrong_key")
            self.assertEqual(blind["probes"], 0)
            self.assertEqual(blind["correct_prefix"], int(layout.order[0] == 0))

    def test_input_validation_and_tap_limit(self):
        trial = KeyTrial(pair(0)[0])
        self.addCleanup(trial.close)
        for action in (None, 0, "play 6", "tap -1", "tap 0\n", "tap 0 play 1"):
            with self.assertRaises(ValueError):
                trial.step(action)
        self.assertEqual(trial.steps, 0)
        for _ in range(6):
            trial.step("tap 0")
            self.assertFalse(trial.done)
        trial.step("tap 0")
        self.assertEqual(trial.reason, "probe_limit")
        self.assertEqual(trial.probes, 6)
        self.assertAlmostEqual(trial.data.time, 6.0)
        with self.assertRaises(RuntimeError):
            trial.step("play 0")
