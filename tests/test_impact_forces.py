"""Deflect force and sensor diagnostics on archived development motion."""

import unittest
from contextlib import closing
from types import SimpleNamespace

import numpy as np
from four_marbles.servo import FourServoTrial

from reasoning_bench.report import read_run
from tools.audit_impact_forces import ARCHIVE, replay, strikes


class ImpactForceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        meta, rows, cases = read_run(ARCHIVE)
        i = meta["case_ids"].index("fd-0000-A")
        cls.meta, cls.case = meta, cases[i]
        # Exercise the sensor math with a prefix of recorded actions on
        # the runner's locally compiled scene. The XML digest is platform
        # dependent. Verify the archive guard independently below.
        with closing(
            FourServoTrial(
                cls.case.layout,
                arm=meta["arm"],
                wrist_sensors=True,
                refine_impacts=True,
                pattern=cls.case.paired_ball,
            )
        ) as trial:
            cls.row = dict(rows[i], scene_sha256=trial.scene_hash)

    def test_decimation_exposes_a_short_pulse_without_changing_impulse(self):
        pair = ("guard_3_back", "marble_2")
        pulse = np.zeros(9)
        pulse[3] = 2.0
        early, late = strikes({pair: {6: pulse, 7: np.ones(9), 12: np.full(9, 0.1)}})
        self.assertEqual(early["at_ms"], 6.375)
        self.assertEqual(early["solver_mns"], 1.25)
        self.assertEqual(early["forward_mns"], 1.0)
        self.assertEqual(early["phase_mns"], [1, 1, 1, 3, 1, 1, 1, 1])
        self.assertEqual(late["at_ms"], 12)
        self.assertEqual(late["phase_n"], [0.1] * 8)

    def test_first_guard_strike_and_projected_wrist_loads(self):
        report = replay(self.meta, self.row, self.case, 74)
        result = report["result"]
        self.assertIsNone(report["archive_differences"])  # Only a command prefix.
        self.assertEqual(result["steps"], 74)
        self.assertEqual(report["solver_steps"], 3700 + 7 * result["refined_ms"])
        self.assertEqual(round(report["forward_peak"]["n"], 4), result["peak_force_n"])
        event = report["strongest_strikes"][0]
        self.assertEqual(event["pair"], ["guard_3_back", "marble_2"])
        self.assertGreater(event["solver_n"], 0.08)
        self.assertGreater(event["solver_mns"], 0.25)
        self.assertAlmostEqual(event["solver_mns"], np.mean(event["phase_mns"]), places=6)
        self.assertEqual(event["solver_n"], max(event["phase_n"]))
        self.assertGreater(np.ptp(event["phase_n"]), 0.01)
        self.assertGreater(report["strike_peaks_outside_wrench_windows"], 0)
        sensors = report["handle"]
        self.assertLess(max(sensors["max_bin_error_mns_mnms"]), 1e-10)
        self.assertEqual(
            [round(x, 5) for x in sensors["solver_peak_n_nm"]],
            [result["peak_handle_force_n"], result["peak_handle_moment_nm"]],
        )
        self.assertTrue(np.all(np.array(sensors["max_packet_rounding_n_nm"]) <= [0.025, 0.001]))

    def test_observer_preserves_production_metrics(self):
        with closing(
            FourServoTrial(
                self.case.layout,
                arm=self.meta["arm"],
                wrist_sensors=True,
                refine_impacts=True,
                pattern=self.case.paired_ball,
            )
        ) as trial:
            for action in self.row["actions"][:2]:
                trial.step(action)
            baseline = trial.result()
        report = replay(self.meta, self.row, self.case, 2)
        self.assertEqual(baseline, report["result"])
        self.assertEqual(report["solver_steps"], 100)
        self.assertEqual(report["strongest_strikes"], [])

    def test_rejects_mismatched_motion_or_non_development_case(self):
        with self.assertRaisesRegex(ValueError, "Scene mismatch"):
            replay(self.meta, dict(self.row, scene_sha256="wrong"), self.case, 1)
        with self.assertRaisesRegex(ValueError, "matching"):
            replay(self.meta, dict(self.row, id="wrong"), self.case, 1)
        with self.assertRaisesRegex(ValueError, "development"):
            replay(self.meta, self.row, SimpleNamespace(seed=42), 1)
