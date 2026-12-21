"""Small signed-force and camera-input checks for the Shuttle release audit."""

import json
import unittest
from contextlib import closing
from pathlib import Path

from lab.core import Trial
from lab.reversing_rail import build

from tools.audit_rail_release import Release, commands

RESET = (
    Path(__file__).resolve().parents[1]
    / "docs/research/trials/rail-shuttle-001/reversing-rail-0064"
)


class ReleaseTests(unittest.TestCase):
    def test_decision_images_and_exactly_one_inserted_action(self):
        row = json.loads((RESET / "episode.json").read_bytes())
        one, staged, hashes = commands(RESET, row)
        self.assertEqual(hashes, [row["calls"][i]["image_sha256"][1] for i in (0, 5)])
        self.assertEqual(one, [r["action"] for r in row["trajectory"]])
        self.assertEqual(staged, [*one[:7], [*one[6][:7], 48, 110], one[7]])
        row["trajectory"][-1]["action"][-1] += 10
        with self.assertRaisesRegex(ValueError, "command mismatch"):
            commands(RESET, row)
        row["calls"][0]["image_sha256"][1] = "altered"
        with self.assertRaisesRegex(ValueError, "image mismatch"):
            commands(RESET, row)

    def test_signed_opposing_pad_loads_in_real_fixture(self):
        with closing(Trial(build(64, 3))) as t:
            # An isolated static squeeze avoids replaying seven long commands.
            t.arm.initialize(t.data, [0, 0.15, 0.143], 0.0278)
            trace = Release()
            t.used = 7
            trace(t)
            t.used = 8
            for _ in range(3):
                t._step()
                trace(t)
            row = {
                "integration_ms": 0.25,
                "success": False,
                "trajectory": [{"after": {}}],
                "final": {},
            }
            measured = trace.metrics(row)
            left, right = measured["pad_impulse_mns"]
            self.assertGreater(left, 0)
            self.assertLess(right, 0)
            self.assertAlmostEqual(left, -right, places=3)
            self.assertEqual(measured["peak_abs_slot_n"], 0)
            self.assertLess(measured["max_step_balance_error_ns"], 1e-12)

    def test_slot_reaction_is_not_assigned_to_the_hand(self):
        with closing(Trial(build(66, 3))) as t:
            t.data.qpos[2] = 0.0042
            t.used = 8
            trace = Release()
            t._step()
            trace(t)
            speed, slot, left, right = trace.samples[0]
            self.assertLess(slot, 0)
            self.assertLess(speed, 0)
            self.assertEqual((left, right), (0, 0))

    def test_recontact_and_commit_exclude_the_following_hold(self):
        trace = Release()
        trace.initial, trace.mass, trace.damping = 0, 0.12, 0
        # A loaded pair, then a renewed left contact and the separate grade.
        trace.samples = [
            (0.001, 0, 0.96, -0.48),
            (0, 0, 0, -0.48),
            (0.002, 0, 0.96, 0),
        ] + [(0.007, 2.4, 0, 0)] * 1000
        row = {"integration_ms": 0.25, "success": True}
        result = trace.metrics(row)
        self.assertEqual(result["pad_recontacts"], [1, 0])
        self.assertEqual(result["last_pad_step"]["impulse_mns"], 0.24)
        self.assertEqual(result["commit_mm_s"], 2)
        self.assertEqual(result["peak_abs_slot_n"], 0)
        trace.samples[0] = (0, 0, 0.48, 0)
        with self.assertRaisesRegex(ValueError, "impulse"):
            trace.metrics(row)
