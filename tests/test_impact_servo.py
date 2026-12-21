"""Verify solver subdivision, motor cadence and physical wrist integration."""

import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from four_marbles.servo import FourServoTrial

from reasoning_bench.report import read_run
from tools.check_gate_phases import phase

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/research/trials/four-deflect-stalled-001"


class ImpactServoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        meta, rows, cases = read_run(ARCHIVE)
        i = next(i for i, c in enumerate(cases) if c.id == "fd-0000-A")
        cls.arm, cls.case, cls.record = meta["arm"], cases[i], rows[i]

    def fixture(self, refine=True, sensors=True):
        return self.enterContext(
            closing(
                FourServoTrial(
                    self.case.layout,
                    arm=self.arm,
                    wrist_sensors=sensors,
                    refine_impacts=refine,
                    pattern=self.case.paired_ball,
                )
            )
        )

    def test_one_ms_wrist_bins_match_all_eighty_individual_samples(self):
        mixed = self.fixture()
        fine = self.fixture(False)
        self.assertNotEqual(mixed.scene_hash, fine.scene_hash)
        # Sensor enablement does not alter the mechanism or solver profile.
        self.assertEqual(fine.scene_hash, self.fixture(False, sensors=False).scene_hash)
        with phase(fine, 125), patch.object(mixed.impact_window, "sample", return_value=True):
            for action in self.record["actions"][:2]:
                for t in (mixed, fine):
                    t.step(action)
                    self.assertFalse(t.done)
                self.assertEqual(mixed.steps, fine.steps)
                self.assertAlmostEqual(mixed.data.time, fine.data.time, places=10)
                np.testing.assert_allclose(mixed.data.qpos, fine.data.qpos, atol=1e-10)
                # The ring cursor wraps on these 50 ms command boundaries.
                self.assertEqual(mixed.wrench_cursor, 0)
                self.assertGreater(np.linalg.norm(fine.wrenches), 0.1)
                np.testing.assert_allclose(
                    mixed.wrenches, fine.wrenches.reshape(10, 8, 2, 6).mean(axis=1), atol=1e-9
                )
                self.assertAlmostEqual(mixed.max_moment, fine.max_moment)
                self.assertAlmostEqual(mixed.max_load, fine.max_load)
                self.assertEqual(mixed.model.opt.timestep, 0.001)

    def test_loaded_tray_uses_extra_steps_only_during_impacts(self):
        trial = self.fixture(sensors=False)
        before = trial.data.time
        with patch.object(trial, "_servo_step", wraps=trial._servo_step) as steps:
            for action in self.record["actions"][:74]:
                trial.step(action)
        self.assertFalse(trial.done)
        result = trial.result()
        self.assertGreater(result["impact_triggers"], 0)
        self.assertGreaterEqual(result["refined_ms"], 16)
        self.assertLess(result["refined_ms"], 200)
        self.assertEqual(trial.impact_window.samples, 3700)
        self.assertEqual(steps.call_count, 3700 + 7 * result["refined_ms"])
        self.assertAlmostEqual(trial.data.time - before, 3.7, places=8)
        self.assertFalse(trial.data.warning.number.any())

    def test_timestep_restored_on_solver_exception(self):
        t = self.fixture()
        with (
            patch.object(t.impact_window, "sample", return_value=True),
            patch.object(t, "_servo_step", side_effect=RuntimeError("solver")),
            self.assertRaisesRegex(RuntimeError, "solver"),
        ):
            t._integrate()
        self.assertEqual(t.model.opt.timestep, 0.001)
