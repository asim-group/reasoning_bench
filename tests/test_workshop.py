"""Mechanics and optional observation import for the standalone two-pan asset."""

import json
import tempfile
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np

from tools.calibrate_workshop import ASSET, _compare, check


class WorkshopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = check()

    def test_asset_is_a_free_three_hinge_system(self):
        m = mj.MjModel.from_xml_path(str(ASSET))
        self.assertEqual((m.nv, m.nu, m.neq), (3, 0, 0))
        for name in ("fulcrum", "swing_left", "swing_right"):
            self.assertEqual(m.joint(name).type[0], mj.mjtJoint.mjJNT_HINGE)
            np.testing.assert_array_equal(m.joint(name).axis, [0, 1, 0])
        for side, sign in (("left", -1), ("right", 1)):
            suspension = m.body("pan_" + side).pos
            np.testing.assert_allclose(suspension, [sign * 0.137, 0, -0.0005])
            np.testing.assert_allclose(suspension, m.geom("pin_" + side).pos)
        self.assertLess(m.body("yoke").ipos[2], 0)
        self.assertEqual(self.report["gravity_m_s2"], 9.81)
        self.assertIsNone(self.report["hardware_comparison"])
        self.assertEqual(json.loads(json.dumps(self.report, allow_nan=False)), self.report)

    def test_load_sweep_is_symmetric_and_resolves_subgram_differences(self):
        self.assertTrue(self.report["numerical_checks_passed"])
        rows = self.report["static"]
        angles = [row["simulated_deg"] for row in rows]
        np.testing.assert_allclose(angles, -np.array(angles[::-1]), atol=1e-4)
        self.assertGreater(min(np.diff(angles)), 0)
        self.assertAlmostEqual(angles[-1], 18, delta=0.01)
        self.assertEqual([row["at_stop"] for row in rows], [True] + [False] * 9 + [True])
        self.assertAlmostEqual(angles[6], 2.527, delta=0.01)
        self.assertLess(self.report["max_static_error_deg"], 0.01)

    def test_impulse_rings_down_at_the_predicted_period(self):
        pulse = self.report["impulse"]
        self.assertGreater(pulse["simulated_peak_deg"], 1)
        self.assertLess(abs(pulse["final_deg"]), 0.05)
        for metric, tolerance in (
            ("initial_rad_s", 0.0002),
            ("period_s", 0.01),
            ("peak_deg", 0.01),
        ):
            self.assertAlmostEqual(
                pulse[f"simulated_{metric}"], pulse[f"predicted_{metric}"], delta=tolerance
            )
        self.assertLess(pulse["max_abs_error_deg"], 0.01)

    def test_csv_pipeline_with_simulation_roundtrip_and_invalid_rows(self):
        # A simulated round trip tests units and repeated trials without claiming lab results.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            header = "left_g,right_g,angle_deg\n"
            row = self.report["static"][7]
            sample = f"{row['left_g']},{row['right_g']},{row['simulated_deg']}\n"
            path.write_text(header + sample * 2, encoding="utf-8")
            comparison = _compare(ASSET.read_bytes(), path)
            self.assertEqual(len(comparison["rows"]), 2)
            self.assertEqual(comparison["rmse_deg"], 0)
            for invalid in ("", "1,1,nan", "1,-1,0", "1,1", "1,1,1,1"):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    path.write_text(header + invalid, encoding="utf-8")
                    _compare(ASSET.read_bytes(), path)
