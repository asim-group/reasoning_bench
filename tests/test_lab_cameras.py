"""Verify policy permissions, view provenance and paired scoring."""

import io
import json
import os
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from lab import agents, audit, cameras
from lab.catalog import build
from lab.cli import _summary
from lab.core import Trial
from lab.cycle import _policy_views
from lab.experiment import joint_library, run
from PIL import Image

from reasoning_bench.cli import main


class CameraTests(unittest.TestCase):
    def test_scratch_frame_has_no_ballast_fingerprint(self):
        for even in range(0, 16, 2):
            with (
                closing(Trial(build("blind-brake", even, 3))) as a,
                closing(Trial(build("blind-brake", even + 1, 3))) as b,
            ):
                q = a.data.qpos.copy()
                frames = cameras.snapshot(a)
                self.assertEqual(frames, cameras.snapshot(b))
                self.assertEqual(set(frames["cameras"]), {"top", "side", "detail"})
                np.testing.assert_array_equal(q, a.data.qpos)
                self.assertTrue(all("mass" not in geom for geom in frames["objects"]))

    def test_contact_strip_samples_both_impacts_at_physics_rate(self):
        record = run("blind-brake", 12, 3)
        actions = [step["action"] for step in record["trajectory"]]
        buf = io.BytesIO()
        Image.new("RGB", (4, 4)).save(buf, format="PNG")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(audit, "picture", return_value=buf.getvalue()),
            patch.object(audit, "_contact_strip") as strip,
        ):
            audit.sheet(
                build("blind-brake", 12, 3), actions, Path(tmp) / "review.png", interface="joints"
            )
            _, history, _, _, impacts = strip.call_args.args
            self.assertEqual(set(impacts), {"front", "rear"})
            self.assertLess(impacts["rear"][0], impacts["front"][0])
            for lane, (k, force) in impacts.items():
                timestamp, _, _, _, point = history[k]
                self.assertGreater(force, 0)
                step = record["integration_ms"] / 1000
                self.assertEqual(step, 0.00025)
                self.assertAlmostEqual(timestamp / step, round(timestamp / step), places=5)
                self.assertEqual(point[1] > 0, lane == "rear")

    @unittest.skipUnless(os.environ.get("BENCH_CYCLES") == "1", "requires Blender")
    def test_real_cycles_inputs(self):
        views = []
        for seed in (0, 1):
            with closing(Trial(build("blind-brake", seed, 3))) as t:
                views.append(cameras.cycles(t, ["top", "side", "detail"]))
        self.assertEqual(views[0], views[1])
        for data in views[0]:
            with Image.open(io.BytesIO(data)) as im:
                self.assertEqual((im.size, im.mode, im.info), ((512, 512), "RGB", {}))

    def test_remove_object_telemetry_at_every_decision_and_review_exact_inputs(self):
        with closing(Trial(build("blind-brake", 0, 3))) as t:
            a = joint_library(t)["probe"][0]
        replies = [({"skills": [], "joints": [a]}, "stub"), ({"skills": [], "joints": []}, "stub")]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(agents, "ask", side_effect=replies) as ask,
            patch.object(cameras, "cycles", side_effect=[[b"a", b"b"], [b"c", b"d"]]) as renderer,
        ):
            folder = Path(tmp)
            row = run(
                "blind-brake",
                0,
                3,
                model="test/stub",
                camera_only=True,
                renderer="cycles",
                folder=folder,
                interface="servo",
                feedback=[{"outcome": "budget", "actions": [a], "observed": {"secret": 1}}],
            )
            self.assertEqual(renderer.call_count, 2)
            prompt = json.loads(ask.call_args.args[2])
            self.assertNotIn("measurements", ask.call_args.args[2])
            self.assertNotIn("secret", ask.call_args.args[2])
            self.assertNotIn("waypoint_library", prompt)
            self.assertIn("joints", prompt["history"][0]["after"])
            self.assertIn("jacobian_mm_rad_per_rad", prompt)
            self.assertEqual(ask.call_args.args[4], [b"c", b"d"])
            self.assertEqual(row["calls"][-1]["image_sha256"][0], sha256(b"c").hexdigest())
            self.assertIn("measurements", row["final"])
            self.assertEqual(_policy_views(row, folder), [b"c", b"d"])
            (folder / "observation-1-0.png").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "evidence mismatch"):
                _policy_views(row, folder)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["replay", tmp]), 0)
            self.assertEqual(renderer.call_count, 2)

    def test_no_silent_camera_fallback(self):
        with (
            patch("lab.cameras.shutil.which", return_value=None),
            self.assertRaisesRegex(ValueError, "Blender"),
        ):
            cameras.cycles(None, ["top"])
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            for args in (
                ["--task", "blind-brake", "--policy", "reference", "--renderer", "cycles"],
                [
                    "--task",
                    "blind-brake",
                    "--model",
                    "test/fake",
                    "--camera-only",
                    "--images",
                    "never",
                ],
                ["--task", "balance", "--policy", "predict", "--renderer", "cycles"],
                ["--task", "blind-brake", "--policy", "reference", "--interface", "hybrid"],
            ):
                self.assertEqual(main(["run", *args, "--out", tmp]), 2)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_pair_scoring(self):
        row = {
            "task": "blind-brake",
            "level": 3,
            "interface": "joints",
            "model": "test",
            "rgb": True,
            "calls": [],
            "success": True,
            "reason": "success",
        }
        one = dict(row, seed=1)
        zero = dict(row, seed=0)
        self.assertEqual(_summary([one])["score"], 0)
        self.assertEqual(_summary([one, dict(zero, success=False, reason="budget")])["score"], 0)
        self.assertEqual(_summary([one, zero])["score"], 100)
        mixed = _summary([one, zero, dict(row, seed=3)])
        self.assertEqual((mixed["score"], mixed["incomplete_pairs"]), (50, 1))
