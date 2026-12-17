"""Numerical checks of the free sphere on the actual Marble Maze deck."""

import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from math import sin
from unittest.mock import patch

from marble_maze.bimanual import scene
from marble_maze.layout import cases

from reasoning_bench.cli import main
from reasoning_bench.physics_check import run_check


class PhysicsCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_check()

    def test_native_model_and_repeatability(self):
        report = self.report
        self.assertIs(report["passed"], True)
        self.assertEqual(report["case_id"], "mm-0000-A")
        self.assertEqual(report["timestep_s"], 0.001)
        self.assertEqual(report["mass_kg"], 0.003)
        self.assertEqual(report["radius_m"], 0.006)
        self.assertEqual(report["gravity_m_s2"], 9.81)
        for moment in report["principal_inertia_kg_m2"]:
            self.assertAlmostEqual(moment, 0.4 * 0.003 * 0.006**2, delta=1e-14)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), run_check())

    def test_free_fall_and_level_tray(self):
        fall = self.report["free_fall"]
        for field in ("measured_m_s2", "half_step_m_s2"):
            self.assertAlmostEqual(fall[field], 9.81, places=6)
        distance_mm = 0.5 * 9.81 * fall["duration_s"] ** 2 * 1000
        error = abs(fall["drop_mm"] - distance_mm)
        self.assertLess(error, 0.5)
        self.assertLess(abs(fall["half_step_drop_mm"] - distance_mm), error)
        level = self.report["level"]
        self.assertEqual(level["duration_s"], 1.0)
        self.assertLess(level["max_drift_mm"], 0.01)
        self.assertLess(level["half_step_max_drift_mm"], 0.01)

    def test_cli_prints_measurements_and_returns_failure(self):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["check-physics", "--json"]), 0)
        self.assertEqual(json.loads(output.getvalue()), self.report)
        output = StringIO()
        with (
            patch(
                "reasoning_bench.physics_check.run_check",
                return_value=self.report | {"passed": False},
            ),
            redirect_stdout(output),
        ):
            self.assertEqual(main(["check-physics"]), 1)
        self.assertIn("Free fall", output.getvalue())
        self.assertIn("4.81°", output.getvalue())
        self.assertIn("against a rail", output.getvalue())
        self.assertIn("SO-101 fm-0000-A", output.getvalue())
        self.assertIn("FAIL", output.getvalue())

    def test_shallow_slope_skims_along_a_rail_and_level_motion_coasts(self):
        samples = self.report["small_motion"]
        free, rail, coast = (samples[k] for k in ("open", "rail", "level_coast"))
        self.assertEqual(samples["pitch_deg"], 0.1)
        self.assertEqual(samples["rail_roll_deg"], 5)
        self.assertLess(rail["travel_mm"], free["travel_mm"])
        for row in (free, rail):
            ratio = row["measured_m_s2"] / row["ideal_m_s2"]
            self.assertGreater(ratio, 0.80)
            self.assertLess(ratio, 1)
            self.assertAlmostEqual(row["spin_rad_s"] * 0.006, row["speed_m_s"], delta=1e-4)
        self.assertLess(coast["speed_m_s"], coast["initial_speed_m_s"])
        self.assertGreater(coast["speed_m_s"], 0.9 * coast["initial_speed_m_s"])
        for row in (free, rail, coast):
            self.assertAlmostEqual(row["travel_mm"], row["half_step_travel_mm"], delta=0.01)

    def test_so101_lifts_level_and_tracks_a_small_roll_with_both_trays(self):
        rows = self.report["so101"]
        self.assertEqual([r["case_id"] for r in rows], ["mm-0000-A", "fm-0000-A"])
        for row, count in zip(rows, (1, 4), strict=True):
            self.assertTrue(row["lifted"])
            self.assertLess(row["max_displacement_mm"], 2)
            self.assertAlmostEqual(row["level_pitch_deg"], 0, delta=0.01)
            self.assertAlmostEqual(row["level_roll_deg"], 0, delta=0.01)
            self.assertEqual(row["commanded_roll_deg"], -0.15)
            self.assertAlmostEqual(row["actual_roll_deg"], -0.15, delta=0.01)
            self.assertEqual(len(row["travel_y_mm"]), count)
            for distance in row["travel_y_mm"]:
                self.assertGreater(distance, 3)
                self.assertLess(distance, 7)

    def test_incline_acceleration_spin_and_step_size(self):
        rows = self.report["inclines"]
        self.assertEqual([r["angle_rad"] for r in rows], [0.04, 0.084, 0.14])
        for row in rows:
            with self.subTest(angle=row["angle_rad"]):
                ideal = 5 / 7 * 9.81 * sin(row["angle_rad"])
                self.assertAlmostEqual(row["ideal_m_s2"], ideal)
                self.assertAlmostEqual(row["measured_m_s2"], ideal, delta=0.03 * ideal)
                self.assertAlmostEqual(row["measured_m_s2"], row["half_step_m_s2"], delta=1e-4)
                self.assertAlmostEqual(row["travel_mm"], row["half_step_travel_mm"], delta=0.1)
                self.assertGreater(row["speed_m_s"], 0)
                self.assertAlmostEqual(row["spin_rad_s"] * 0.006, row["speed_m_s"], delta=1e-4)
                self.assertLess(row["max_tilt_error_rad"], 1e-5)

    def test_wall_impacts_invalidate_the_measurement(self):
        case = cases()[0]
        blocked = replace(case.layout, edges=case.layout.edges - {((0, 0), (1, 0))})
        with (
            patch(
                "reasoning_bench.physics_check.cases", return_value=[replace(case, layout=blocked)]
            ),
            self.assertRaisesRegex(RuntimeError, "struck a wall"),
        ):
            run_check()

    def test_halving_gravity_changes_measured_acceleration_and_fails_check(self):
        source, model = scene(cases()[0].layout, None)
        model.opt.gravity[2] *= 0.5
        with patch("reasoning_bench.physics_check.scene", return_value=(source, model)):
            report = run_check()
        self.assertFalse(report["passed"])
        self.assertAlmostEqual(report["free_fall"]["measured_m_s2"], 9.81 / 2)
        for half, normal in zip(report["inclines"], self.report["inclines"], strict=True):
            self.assertAlmostEqual(half["measured_m_s2"] / normal["measured_m_s2"], 0.5, delta=0.01)
