"""Independent geometry and reaction-force checks for Hurdle replays."""

import json
import unittest
from math import cos, sin
from types import SimpleNamespace

import numpy as np

from tools.audit_hurdle_sweep import ARCHIVE, contact_power, projections, replay, sweep, traversed


class HurdleSweepTests(unittest.TestCase):
    def test_one_solved_force_at_both_velocities(self):
        contact = SimpleNamespace(efc_address=0, dim=4)
        force = np.array([10.0, 4.0, 0, -0.01])
        before = np.array([-0.2, 0.1, 0.4, 3])
        data = SimpleNamespace(
            efc_J=np.eye(4).ravel(),
            efc_force=force,
            efc_vel=before,
            qvel=np.array([-0.08, 0.04, 0.3, -1]),
        )
        power = contact_power(data, contact, force, before)
        np.testing.assert_allclose(power, [[-2, -0.8], [0.4, 0.16], [-0.03, 0.01]])
        with self.assertRaisesRegex(ValueError, "pre-step velocity"):
            contact_power(data, contact, force, data.qvel)

    def test_intermediate_collision_by_translation_or_rotation(self):
        for endpoints in ([[0, 0], [82, 0]], [[41, -0.5], [41, 0.5]]):
            q = np.array(endpoints)
            self.assertTrue((projections(q, 41)[0] > 0).all())
            report = sweep(q, 41, 125)
            self.assertFalse(report["certified_separated"])
            self.assertEqual(report["hidden_overlaps"], 1)
            self.assertIsNone(report["distance_lower_bound_mm"])

    def test_constant_tilt_exposes_lowest_corner(self):
        angle = 0.5
        q = np.column_stack((np.linspace(0, 120, 241), np.full(241, angle)))
        minimum = 110 - 84 * cos(angle) - 12 * sin(angle) - 27
        report = sweep(q, 41, 125)
        self.assertTrue(report["certified_separated"])
        self.assertTrue(traversed(q, 41))
        self.assertFalse(traversed(q[::-1], 41))
        self.assertFalse(traversed(q[-1:], 41))
        self.assertAlmostEqual(report["dense_min_vertical_mm"], minimum, places=5)
        self.assertTrue(0 < report["distance_lower_bound_mm"] <= minimum)

    def test_entry_occurs_halfway_between_two_states(self):
        # First touch is X = 41 - 1.5 - 12 = 27.5 mm.
        report = sweep(np.array([[27, 0], [28, 0]]), 41, 125)
        self.assertEqual(report["first_overlap_state"], 1)
        self.assertAlmostEqual(report["estimated_entry_before_overlap_us"], 62.5)
        self.assertFalse(report["certified_separated"])

    def test_first_astra_command_hits_the_handle_before_the_ridge(self):
        path = ARCHIVE / "rail-hurdle-astra-001/reversing-rail-0128/episode.json"
        report = replay(json.loads(path.read_bytes()), 0.001)
        self.assertEqual(report["reason"], "overload")
        self.assertTrue(report["certified_separated"])
        self.assertFalse(report["crossed"])
        self.assertFalse(report["clean_pass_after_index"])
        step = report["terminal_step"]
        self.assertEqual(step["ridge"]["normal_n"], 0)
        self.assertGreater(step["hand"]["normal_n"], 120)
        for field in ("power_entering_w", "power_exiting_w"):
            watts = step["hand"][field]
            self.assertLess(watts["total"], 0)
            self.assertAlmostEqual(
                watts["normal"] + watts["sliding"] + watts["angular"], watts["total"], places=5
            )
        self.assertAlmostEqual(
            step["hand"]["step_mns"], step["hand"]["normal_n"] * 0.0625, places=5
        )
