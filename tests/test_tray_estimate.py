"""Public-only reconstruction of travel at the tray center."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from reasoning_bench.robot_tools import commands, describe, estimate_tray, instructions


class TrayEstimateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        archive = Path(__file__).resolve().parents[1] / "docs/research/trials/union-gate-astra-001"
        cls.calls = [
            event
            for event in map(json.loads, (archive / "decisions.jsonl").read_text().splitlines())
            if event["status"] == "motion"
        ]

    def setUp(self):
        self.obs = deepcopy(self.calls[0]["request"]["measurements"])
        self.obs.update(maze="escapement", start_at_gate=True)

    def test_existing_requests_and_motor_commands_unchanged(self):
        for event in self.calls:
            request = event["request"]
            old = request["measurements"]
            obs = dict(old, maze="escapement", start_at_gate=True)
            self.assertEqual(instructions(obs), request["interface"])
            self.assertEqual(describe(obs), old)
            new = describe(obs, tray_estimate=True)
            self.assertEqual(new, dict(old, tray_estimate=estimate_tray(old)))
            self.assertEqual(
                commands(old, "servo", event["arguments"]),
                commands(new, "servo", event["arguments"]),
            )

    def test_public_measurements_only(self):
        expected = estimate_tray(describe(self.obs))
        self.obs.update(tray_estimate="forged", tray_center_mm=[10, 10], gate=-1)
        self.obs["robot"]["tray_velocity"] = [-30, -10]
        before = deepcopy(self.obs)
        actual = describe(self.obs, tray_estimate=True)
        self.assertEqual(expected, actual["tray_estimate"])
        self.assertNotIn("tray_velocity", actual["robot"])
        self.assertEqual(before, self.obs)
        self.assertIn("vxy_mm_s", instructions(self.obs, tray_estimate=True))

    def test_mean_of_both_pad_velocities_and_angular_correction(self):
        robot = self.obs["robot"]
        robot["midpoint_mm"] = [1.5, -2, 45]
        jac = np.zeros((2, 6, 5))
        jac[:, 0, 0] = 10
        jac[:, 1, 0] = 20
        robot["pad_jacobian"] = jac.tolist()
        robot["qvel"] = [1, 0, 0, 0, 0, 2, 0, 0, 0, 0]
        self.obs["proprio"][3:7] = [0, 0, 0.2, -0.1]
        self.assertEqual(estimate_tray(self.obs), {"xy_mm": [1.5, -2.0], "vxy_mm_s": [18.0, 36.0]})
        self.obs["proprio"][3:7] = [-0.1, 0.1, 0, 0]
        self.assertEqual(estimate_tray(self.obs), {"xy_mm": [-1.5, -5.0], "vxy_mm_s": [15.0, 30.0]})

    def test_only_with_wrist_feedback_and_both_grips(self):
        opened = dict(self.obs, grasped=False)
        self.assertIsNone(describe(opened, tray_estimate=True)["tray_estimate"])
        for bad in (dict(self.obs, track="continuous"), dict(self.obs, robot={})):
            for fn in (describe, instructions):
                with self.assertRaises(ValueError):
                    fn(bad, tray_estimate=True)
