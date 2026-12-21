"""Public warning checks and unchanged recorded failures for the tray audit."""

import json
import unittest
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reasoning_bench import robot_tools
from reasoning_bench.protocol import make_trial
from reasoning_bench.report import read_run
from tools.check_tray_limits import AGENT, CONTROL, projected, start

TRIALS = Path(__file__).resolve().parents[1] / "docs/research/trials"


class TrayLimitTests(unittest.TestCase):
    def setUp(self):
        self.command = [0, 0, *([0.005, 0, 0, 0, 0] * 2)]
        jacobian = np.zeros((2, 6, 5))
        jacobian[:, 2, 0] = [100, 300]
        self.reading = {
            "grasped": True,
            "proprio": [0, 0, 0.071],
            "robot": {
                "pad_jacobian": jacobian.tolist(),
                "handle_wrenches": [[0.0] * 6, [0.0] * 6],
            },
        }

    def test_strict_height_guard_uses_both_pads_before_rounding(self):
        self.assertIsNone(projected(self.reading, self.command)["reason"])
        self.reading["proprio"][2] += 1e-8
        snapshot = deepcopy((self.reading, self.command))
        report = projected(self.reading, self.command)
        self.assertEqual(report["reason"], "height")
        self.assertEqual(report["next_z_mm"], 72.0)
        self.assertEqual((self.reading, self.command), snapshot)
        self.reading["grasped"] = False
        self.assertIsNone(projected(self.reading, self.command)["reason"])

    def test_moment_uses_larger_vector_norm_and_ignores_force(self):
        wrist = self.reading["robot"]["handle_wrenches"][1]
        wrist[:3] = [0.0, 0.2, 0.9]
        self.assertIsNone(projected(self.reading, self.command)["reason"])
        wrist[4] = 0.135
        self.assertEqual(projected(self.reading, self.command)["reason"], "moment")
        wrist[3:] = [0.1, 0.0, -0.1]
        report = projected(self.reading, self.command)
        self.assertEqual(report["peak_nm"], 0.14142)
        self.assertEqual(report["reason"], "moment")

    def test_runtime_disagreement_fails_loudly(self):
        with (
            patch.object(robot_tools, "servo_warning", return_value={"reason": "height"}),
            self.assertRaisesRegex(ValueError, "disagrees"),
        ):
            projected(self.reading, self.command)

    def test_actual_agent_did_not_see_the_last_intermediate_samples(self):
        folder = TRIALS / AGENT
        _, rows, _ = read_run(folder)
        _, controls, _ = read_run(TRIALS / CONTROL)
        self.assertEqual(
            {r["id"]: r["scene_sha256"] for r in rows},
            {r["id"]: r["scene_sha256"] for r in controls},
        )
        self.assertTrue(all(c["success"] for c in controls))
        events = [
            json.loads(line) for line in (folder / "decisions.jsonl").read_text().splitlines()
        ]
        self.assertCountEqual(
            [row["reason"] for row in rows], ["workspace_limit", "handle_overload"]
        )
        for row in rows:
            calls = [e for e in events if e["episode"] == row["id"] and e["status"] == "motion"]
            for call in calls:
                before = call["request"]["measurements"]
                action = row["actions"][call["step"]]
                self.assertIsNone(projected(before, action)["reason"])
            last = calls[-1]
            self.assertLess(last["executed"], last["arguments"]["ticks"])
            self.assertGreater(last["executed"], 1)
            terminal = last["after"]
            if row["reason"] == "workspace_limit":
                self.assertEqual(terminal["proprio"][2], 0.072)
            else:
                moments = np.asarray(terminal["robot"]["handle_wrenches"])[:, 3:]
                self.assertLess(np.linalg.norm(moments, axis=1).max(), 0.18)
                self.assertGreater(row["peak_handle_moment_nm"], 0.18)

    def test_refined_probe_keeps_sensor_and_motor_clocks(self):
        meta, rows, cases = read_run(TRIALS / AGENT)
        # Generate the clock test's scene with the public runner on this host.
        # Recorded XML digests can differ across platforms. The audit must
        # still reject any mismatch before applying recorded commands.
        case = cases[0]
        with closing(
            make_trial(
                "servo",
                case.layout,
                task=meta["task"],
                robot=meta["robot"],
                arm=meta["arm"],
                camera_only=True,
                camera=meta["camera"],
                wrist_sensors=True,
                union_deck=True,
                ball=case.paired_ball,
            )
        ) as local:
            fingerprint = local.scene_hash
        with self.assertRaisesRegex(ValueError, "Unexpected scene hash"):
            start(meta, case, {"scene_sha256": "0" * 64}, 1000)
        if rows[0]["scene_sha256"] != fingerprint:
            with self.assertRaisesRegex(ValueError, "Unexpected scene hash"):
                start(meta, case, rows[0], 1000)
        for dt in (1000, 500, 250):
            with closing(start(meta, case, {"scene_sha256": fingerprint}, dt)) as t:
                t.step(rows[0]["actions"][0])
                self.assertAlmostEqual(t.data.time, 0.05)
                self.assertEqual(t.readings(True)["time_ms"], 50)
                self.assertEqual(len(t.wrenches) * dt, 10_000)
                end = t.end_window()
                self.assertEqual(end["samples_ms_z_mm_peak_nm"][-1][0], 50)
                self.assertAlmostEqual(end["actual_z_mm"], t.data.qpos[2] * 1000, places=5)
                self.assertAlmostEqual(t.max_torque, t.max_moment)
