"""Use the public actor boundary to isolate visual evidence after calibration."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import check_probe_feedback as study


class ProbeFeedbackTests(unittest.TestCase):
    def test_order_and_control(self):
        labels = study.order(8, 3, 17)
        self.assertEqual(labels, study.order(8, 3, 17))
        for start in range(0, 9, 3):
            self.assertCountEqual(labels[start : start + 3], ["8", "9", "frozen"])
        for position in range(3):
            self.assertCountEqual(labels[position::3], ["8", "9", "frozen"])
        legacy = study.order(8, 3, 17, "blind-brake-camera-v1")
        self.assertEqual(legacy[2::3], ["8"] * 3)
        with self.assertRaises(ValueError):
            study.order(8, 0, 0)
        with self.assertRaises(ValueError), study.prepare(9, render=False):
            self.fail("Only even seeds may name a pair")

    def test_stop_if_reset_or_nonvisual_inputs_differ(self):
        with (
            patch.object(study, "cycles", side_effect=[[b"a"], [b"b"], [b"c"]]),
            self.assertRaisesRegex(ValueError, "Reset cameras"),
            study.prepare(8, render=True),
        ):
            self.fail("Unequal reset images")
        with (
            patch.object(study, "decision_request", side_effect=[("x", "a", {}), ("x", "b", {})]),
            self.assertRaisesRegex(ValueError, "nonvisual"),
            study.prepare(8, render=False),
        ):
            self.fail("Unequal post-probe history")

    def test_only_pixels_vary_and_both_physical_trials_must_pass(self):
        initial = [b"initial", b"initial-side"]
        views = [initial, [b"8", b"8-side"], initial, [b"9", b"9-side"]]

        def actor(model, role, prompt, schema, images):
            launch = json.loads(prompt)["waypoint_library"]["launch"]
            self.assertEqual(launch[4][-1], 460)
            launch[4][-1] = {b"8": 270, b"9": 330, b"initial": 270}[images[0]]
            return {"skills": [], "joints": launch}, "test"

        def replay(slug, seed, level, *, actions, dt, **kw):
            # Seed 9 wins only at the nominal step and must score zero.
            ok = actions[10][-1] == (270 if seed == 8 else 330) and (seed == 8 or dt == 0.002)
            return {
                "integration_ms": 1000 * dt / 4,
                "success": ok,
                "reason": "success" if ok else "budget",
                "physics": {
                    "warnings": 0,
                    "external": False,
                    "peak_speed_ratio": 0.5,
                    "penetration_mm": 0.3,
                },
                "final": {"measurements": {"front_blue_mm": [47, -62]}},
            }

        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "study"
            with (
                patch.object(study, "cycles", side_effect=views),
                patch.object(study.agents, "ask", side_effect=actor) as ask,
                redirect_stdout(io.StringIO()),
            ):
                study.collect(folder, 8, 1, "codex/test", 17)
            self.assertEqual(ask.call_count, 3)
            self.assertEqual(len({study.digest(c.args[:4]) for c in ask.call_args_list}), 1)
            for call in ask.call_args_list:
                self.assertNotIn("measurements", call.args[2])
                self.assertEqual(len(json.loads(call.args[2])["history"]), 6)
            with patch.object(study, "run", side_effect=replay) as simulate:
                result = study.score(folder)
            self.assertEqual(simulate.call_count, 12)
            metrics = study.contrasts(result, 8)
            self.assertEqual(metrics["matched"]["wins_per_block"], [1])
            self.assertEqual(metrics["swapped"]["wins_per_block"], [0])
            self.assertEqual(metrics["fixed_8"]["wins_per_block"], [1])
            self.assertEqual(
                result["both_steps"],
                {
                    "matched": {"trials": 2, "success": 1},
                    "swapped": {"trials": 2, "success": 0},
                    "frozen": {"trials": 2, "success": 1},
                },
            )
            (folder / "8-side.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Camera evidence"):
                study.score(folder)
