"""Public feedback, paired interventions and the physical win condition."""

import os
import unittest
from contextlib import ExitStack, closing

import numpy as np
from balance.control import BalanceOracle, BalanceTrial
from balance.layout import HOLD_MS, Layout, cases, pair
from balance.predict import BalancePolicy

from reasoning_bench.presets import PRESETS


class BalanceTests(unittest.TestCase):
    def test_mat_peak_during_unload_and_live_angle(self):
        from reasoning_bench.live import _telemetry

        frames = {}

        def watch(trial):
            if trial.ticks in (4140, 4160):
                frames[trial.ticks] = _telemetry("balance", trial)[0]

        with closing(BalanceTrial(pair(0, level=4)[0], arm=PRESETS["panda"], on_frame=watch)) as t:
            t.step("probe 2 250")
            self.assertLess(t.peak_mat, 10)
            t.step("place 2 64")
            row = t.result()
            self.assertTrue(row["success"])
            self.assertAlmostEqual(row["peak_force_n"], 8.74, delta=0.1)
            self.assertAlmostEqual(row["peak_mat_normal_n"], 71.57, delta=0.2)
            self.assertAlmostEqual(row["peak_mat_20ms_n"], 14.10, delta=0.05)
            self.assertIn("Needle +11.77", frames[4140])
            self.assertIn("40 ms mean", frames[4160])
            self.assertIn("15.26 N", frames[4160])

    def test_pairs_require_different_answers(self):
        for level in range(1, 5):
            dev, test = (cases(s, level=level) for s in ("dev", "test"))
            self.assertEqual(len(dev), 20)
            self.assertEqual(len(test), 60)
            self.assertEqual(len({case.id for case in dev + test}), 80)
            for seed in {c.seed for c in dev + test}:
                a, b = pair(seed, level=level)
                self.assertEqual(a.public(), b.public())
                ra, rb = (BalanceOracle(item).act({}).split() for item in (a, b))
                if level < 4:
                    self.assertNotEqual(ra[1], rb[1])
                else:
                    self.assertEqual(a.masses, b.masses)
                    self.assertEqual(a.trim_x, -b.trim_x)
                    self.assertGreater(abs(int(ra[2]) - int(rb[2])), 10)

    def test_wrong_cube_fails_even_when_level(self):
        with closing(BalanceTrial(Layout(1, (0.1, 0.2, 0.3)))) as trial:
            trial.step("place 0 240")
            self.assertEqual(trial.dwell, HOLD_MS)
            self.assertEqual(trial.reason, "wrong_cube")
            self.assertFalse(any(trial.data.eq_active))
            with self.assertRaises(RuntimeError):
                trial.step("place 2 80")

    def test_extreme_probe_return_is_graspable_before_reference_moves(self):
        layout = pair(128, level=4)[0]
        with closing(BalanceTrial(layout, arm=PRESETS["panda"])) as trial:
            trial.step("probe 0 250")
            self.assertAlmostEqual(trial.data.joint("reference_slide").qpos[0], 0, delta=0.0001)
            self.assertEqual(len(trial.readings()["needle_deg"]), 8)
            trial.step(BalanceOracle(layout).act({}))
            self.assertEqual(trial.reason, "success")
            self.assertAlmostEqual(
                trial.data.joint("reference_slide").qpos[0],
                (240 - layout.final_reference_mm) / 1000,
                delta=0.0001,
            )

    def test_initial_proprioception_matches_and_probe_feedback_differs(self):
        results = []
        for layout in pair(0, level=4):
            with closing(BalanceTrial(layout, arm=PRESETS["panda"])) as trial:
                initial = trial.drive.joint_state(trial.data)
                for step in ("probe 0 110", "probe 1 110"):
                    trial.step(step)
                results.append((initial, trial.readings()))
        (joints_a, a), (joints_b, b) = results
        self.assertEqual(joints_a, joints_b)
        self.assertNotEqual(a.pop("needle_deg"), b.pop("needle_deg"))
        self.assertEqual(a, b)

    def test_predict_from_public_readings(self):
        for level in range(1, 5):
            for case in cases(level=level):
                with self.subTest(case=case.id), closing(BalanceTrial(case.layout)) as trial:
                    policy = BalancePolicy()
                    while not trial.done:
                        trial.step(policy.act(trial.readings()))
                    self.assertEqual(trial.reason, "success")
                    self.assertEqual(trial.data.qfrc_applied[trial.axis], 0)
                    self.assertGreater(trial.probes, 0)
                    self.assertLessEqual(trial.probes, case.layout.probe_limit)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "Requires OpenGL")
    def test_identical_initial_rgb_different_physical_response(self):
        for level in range(1, 5):
            a, b = pair(0, level=level)
            cube = a.masses.index(max(a.masses))
            with self.subTest(level=level), ExitStack() as stack:
                left, right = [
                    stack.enter_context(closing(BalanceTrial(layout, arm=PRESETS["panda"])))
                    for layout in (a, b)
                ]
                # Check both initial configurations before rendering any movement.
                np.testing.assert_array_equal(left.data.geom_xpos, right.data.geom_xpos)
                np.testing.assert_array_equal(left.data.geom_xmat, right.data.geom_xmat)
                np.testing.assert_array_equal(left.model.tex_data, right.model.tex_data)
                np.testing.assert_array_equal(left.model.geom_rgba, right.model.geom_rgba)
                # Independent macOS GL contexts occasionally round one colour
                # channel differently by one unit, even on the same layout.
                delta = np.abs(left.image().astype(int) - right.image())
                self.assertLessEqual(delta.max(), 1)
                self.assertLessEqual(np.count_nonzero(delta), 4)
                for trial in (left, right):
                    trial.step(f"probe {cube} 80")
                self.assertFalse(np.array_equal(left.image(), right.image()))
