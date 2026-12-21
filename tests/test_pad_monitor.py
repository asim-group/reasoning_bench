"""Sensor fidelity, motion limits and blind replay of covered latch approaches."""

import json
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from lab.cli import _logs
from lab.core import Trial
from lab.keeper import PadMonitor, build

from examples.keeper import FixedShallow, Overpress
from tools.check_keeper_trials import check_frames
from tools.check_pad_monitor import paired, replay, signature, summary

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/research/trials/keeper-astra-001"


class PadMonitorTests(unittest.TestCase):
    def test_batch_exposures_and_tampered_commands(self):
        root = ARCHIVE.with_name("keeper-astra-005")
        rows = _logs(root)
        audit = check_frames(root, rows)
        self.assertEqual(audit["exposures"], 24)
        self.assertEqual(audit["unique_frames"], 22)
        self.assertEqual(audit["decision_steps"]["spring-latch-0145"][:4], [0, 1, 2, 4])
        first = rows["spring-latch-0144"]["calls"][0]
        first["response"]["joints"][0][0] += 0.001
        with self.assertRaisesRegex(ValueError, "Changed command"):
            check_frames(root, rows)
        first["image_sha256"] = ["0" * 64]
        with self.assertRaisesRegex(ValueError, "Changed frame"):
            check_frames(root, rows)

    def test_shear_is_evidence_only_after_the_push(self):
        actions = [list(c) for c in FixedShallow.path]
        blocked = replay(144, 2, actions[:4], "report")
        clear, protected = paired(146, 2, actions)
        self.assertEqual(signature(blocked, 3), signature(clear, 3))
        self.assertNotEqual(signature(blocked, 4), signature(clear, 4))
        self.assertGreater(sum(blocked["pad_history"][3]["opposition_y_n"]), 4)
        self.assertEqual(sum(clear["pad_history"][3]["opposition_y_n"]), 0)
        self.assertTrue(clear["success"])
        for key in ("trajectory", "pad_history", "physics"):
            self.assertEqual(clear[key], protected[key])
        self.assertEqual(clear["physics"], replay(146, 2, actions, None)["physics"])

    def test_interruption_preserves_pose_and_settle_readings(self):
        for seed, reason, step in ((128, "travel", 3), (129, "cover", 1)):
            with self.subTest(seed=seed):
                path = ARCHIVE / f"spring-latch-{seed:04d}" / "episode.json"
                source = json.loads(path.read_text())
                actions = [row["action"] for row in source["trajectory"]]
                normal, guarded = paired(seed, 2, actions)
                self.assertEqual(normal["physics"], source["physics"])
                self.assertEqual(normal["reason"], "overload")
                self.assertEqual(signature(normal, step - 1), signature(guarded, step - 1))
                self.assertEqual(guarded["reason"], "plan_ended")
                self.assertEqual(summary(guarded)["interruption"], reason)
                self.assertEqual(len(guarded["pad_history"]), step)
                self.assertEqual(len(guarded["trajectory"]), step)
                last = guarded["final"]
                self.assertGreater(last["pads"]["min_xyz_mm"][2], 59 if reason == "travel" else 77)
                self.assertNotEqual(last["joints"]["qpos"], actions[step - 1][:7])
                self.assertLess(summary(guarded)["peak_n"], summary(normal)["peak_n"])
                peak = max(row["after"]["pads"]["peak_n"] for row in guarded["trajectory"])
                self.assertAlmostEqual(peak, summary(guarded)["peak_n"], delta=0.051)

    def test_overpress_inside_the_envelope_still_fails(self):
        normal, guarded = paired(146, 2, [list(c) for c in Overpress.path])
        self.assertEqual(normal["reason"], "overload")
        self.assertEqual(summary(normal), summary(guarded))
        self.assertIsNone(summary(guarded)["interruption"])

    def test_outward_motion_is_directional(self):
        with closing(Trial(build(144, 1))) as trial:
            sensor = PadMonitor(trial, "guard")
            # Move outward while already below the roof. Inward motion
            # and small measurement changes should allow recovery.
            with patch.object(sensor, "bounds", return_value=((-21, 0, 68), (21, 0, 90))):
                for prior, expected in ((21.01, False), (20.999, False), (20.99, True)):
                    sensor.previous = (68, prior)
                    self.assertEqual(sensor.stop(trial), expected)
                self.assertEqual(sensor.interruption, "cover")
                sensor.begin(trial)
                self.assertIsNone(sensor.interruption)
