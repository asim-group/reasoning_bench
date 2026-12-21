"""Verify servo access, contact timing and persisted Pendulum Dock scores."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from lab.experiment import run
from lab.pendulum_dock import build, layout

from examples.pendulum_dock import stroke
from reasoning_bench.cli import main
from tools.plan_pendulum import plan


class PendulumCliTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "dock"

    def cli(self, *args, status=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = main(list(map(str, args)))
        self.assertEqual(code, status, err.getvalue())
        return out.getvalue()

    def test_require_the_direct_visual_interface(self):
        flags = ["run", "--task", "pendulum-dock", "--out", self.out, "--model", "codex/test"]
        for extra in (
            [],
            ["--interface", "joints", "--camera-only"],
            ["--camera-only", "--seeds", 0, 32],
            ["--camera-only", "--seeds", 32, 64],
            ["--camera-only", "--seeds", 95, 96],
        ):
            self.cli(*flags, *extra, status=2)
            self.assertFalse(self.out.exists())
        self.assertIn("contact timer", self.cli("describe", "pendulum-dock"))

    @patch("lab.experiment.picture", side_effect=lambda t, view: view.encode())
    @patch("lab.agents.ask")
    def test_agents_receive_images_and_rounded_pads_without_private_state(self, ask, picture):
        approach = [stroke(-100, 560, 60), stroke(-100, 260)]
        ask.side_effect = [
            ({"skills": [], "joints": batch}, "test") for batch in (approach, [])
        ] * 2
        summary = json.loads(
            self.cli(
                "run",
                "--task",
                "pendulum-dock",
                "--model",
                "codex/test",
                "--camera-only",
                "--level",
                3,
                "--seeds",
                32,
                33,
                "--out",
                self.out,
                "--json",
            )
        )
        self.assertEqual(summary["pairs_solved"], 0)
        self.assertEqual(summary["interface"], "servo")
        for request in ask.call_args_list:
            _, _, prompt, schema, images = request.args
            packet = json.loads(prompt)
            self.assertEqual(images, [b"top", b"side"])
            self.assertNotIn("waypoint_library", prompt)
            self.assertNotIn("measurements", prompt)
            self.assertEqual(packet["available"], [])
            self.assertEqual(schema["properties"]["joints"]["items"]["minItems"], 9)
            self.assertIn("1950 ms", packet["goal"])
            for item in packet["pad_history"]:
                for key, values in item.items():
                    ndigits = 2 if key.endswith("_ns") else 1
                    self.assertTrue(all(v == round(v, ndigits) for v in values))
        self.assertEqual(ask.call_args_list[0].args[2], ask.call_args_list[2].args[2])
        self.assertIn("Verified 2", self.cli("replay", self.out))
        path = self.out / "pendulum-dock-0032" / "episode.json"
        row = json.loads(path.read_bytes())
        self.assertGreater(row["journey"]["elapsed_ms"], 0)
        row["journey"]["elapsed_ms"] = None
        path.write_text(json.dumps(row))
        self.cli("replay", self.out, status=2)

    def test_strict_clock_changes_neither_the_load_nor_the_pair(self):
        for seed in range(32):
            self.assertEqual(layout(seed, 3), layout(seed + 32, 3))
        self.assertEqual(build("pendulum-dock", 0, 3).world, build("pendulum-dock", 32, 3).world)
        with self.assertRaisesRegex(ValueError, "Invalid Pendulum Dock"):
            run("pendulum-dock", 0, 3, interface="joints", actions=[stroke(-100, 10, 60)])

    def test_remount_preserves_mechanism_and_timing_without_giving_the_offset(self):
        for seed in range(32, 64):
            fixed = build("pendulum-dock", seed, 3)
            moved = build("pendulum-dock", seed + 32, 3)
            self.assertEqual(fixed.world, moved.world)
            self.assertEqual(fixed.prompt, moved.prompt)
            self.assertEqual(fixed.reference_skills, moved.reference_skills)
            self.assertEqual(fixed.sensor_profile, moved.sensor_profile)
            self.assertNotEqual(fixed.cameras, moved.cameras)

    def test_displaced_pair_replays_and_reports_a_separate_condition(self):
        summary = json.loads(
            self.cli(
                "run",
                "--task",
                "pendulum-dock",
                "--policy",
                "reference",
                "--level",
                3,
                "--seeds",
                64,
                65,
                "--out",
                self.out,
                "--json",
            )
        )
        self.assertEqual(summary["camera_mount"], "displaced")
        self.assertEqual(summary["pairs_solved"], 1)
        self.assertIn("Verified 2", self.cli("replay", self.out))

    def test_privileged_search_replays_through_both_official_grades(self):
        report = plan(0)
        self.assertEqual(len(report["actions"]), 6)
        self.assertEqual([r["integration_ms"] for r in report["replays"]], [0.5, 0.25])
        for row in report["replays"]:
            self.assertEqual(row["reason"], "success")
            self.assertGreaterEqual(row["journey"]["longest_hold_ms"], 250)
