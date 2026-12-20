"""Variable port geometry, observation controls and separate grasped starts."""

import json
import os
import tempfile
import unittest
from contextlib import closing
from itertools import islice
from pathlib import Path
from unittest.mock import patch

from lab.catch_transfer import CROSSED, START, STOP, reference_ms, settings
from lab.cli import _options, _summary, _verify
from lab.core import Trial
from lab.cycle import _policy_views
from lab.experiment import decision_request, run
from lab.moving_catch import GRASP, build
from lab.pads import PadFeedback

from reasoning_bench.cli import parser
from tools.check_crossed_exposures import cases as crossed_cases
from tools.check_port_transfer import cases, replay

TASK = "moving-catch"


class TransferTests(unittest.TestCase):
    def test_quartet_factors_and_time_bounds(self):
        for seed in range(START, STOP):
            first, final, port = settings(seed)
            self.assertEqual(settings(seed ^ 1)[::2], (first, port))
            self.assertEqual(settings(seed ^ 2)[:2], (first, final))
            self.assertGreaterEqual(abs(settings(seed ^ 2)[2] - port), 8)
            self.assertGreater(abs(settings(seed ^ 1)[1] - final), 2)
            self.assertTrue(100 <= reference_ms(first, final, port) <= 5000)
        with self.assertRaises(ValueError):
            settings(STOP + len(CROSSED))

    def test_port_and_drag_hidden_in_direct_and_grid_requests(self):
        requests = []
        for seed in range(160, 164):
            with closing(Trial(build(TASK, seed, 3))) as t:
                t.pads = PadFeedback(t.model, t.dt)
                requests.append(
                    [
                        decision_request(t, [], interface, None, camera_only=True)
                        for interface in ("joints", "servo")
                    ]
                )
                # Check that the actual opening moved along with the two guide marks.
                body = t.model.body("chute")
                lip = t.model.geom(body.geomadr[0])
                self.assertAlmostEqual((lip.pos[0] + lip.size[0]) * 1000, settings(seed)[2] - 18)
        self.assertTrue(all(x == requests[0] for x in requests))
        self.assertNotIn("waypoint_library", requests[0][1][1])
        self.assertNotIn("measurements", requests[0][1][1])

    def test_crossed_releases_change_timing_at_one_opening(self):
        for seed in range(STOP, STOP + len(CROSSED)):
            rates = settings(seed)
            self.assertEqual(rates[0], settings(seed ^ 2)[0])
            self.assertEqual(rates[2], settings(seed ^ 1)[2])
            for other in (seed ^ 1, seed ^ 2):
                self.assertGreater(abs(reference_ms(*rates) - reference_ms(*settings(other))), 300)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_each_exposure_has_an_identical_three_camera_twin(self):
        rows = [info for seed, dt, actions, info in crossed_cases(STOP, "mujoco") if dt == 0.002]
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({r["requests_sha256"] for r in rows}), 1)
        for i in range(0, len(rows), 3):
            matched, early, late = rows[i : i + 3]
            self.assertEqual(matched["frames_sha256"][2], early["frames_sha256"][2])
            self.assertEqual(matched["frames_sha256"][1], late["frames_sha256"][1])
            self.assertEqual(len({r["transfer_ms"] for r in (matched, early, late)}), 3)

    def test_grasped_start_is_charged_labeled_and_replayed(self):
        expected = [list(v) for v in GRASP]
        source = Path(__file__).resolve().parents[1] / "docs/research/trials/catch-burst-servo-001"
        original = json.loads((source / "moving-catch-0144/episode.json").read_bytes())
        self.assertEqual(expected, [s["action"] for s in original["trajectory"][:3]])
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("lab.cameras.cycles", return_value=[b"top", b"side", b"front"]),
            patch(
                "lab.experiment.agents.ask", return_value=({"skills": [], "joints": []}, "test")
            ) as ask,
        ):
            row = run(
                TASK,
                145,
                3,
                model="test",
                interface="servo",
                renderer="cycles",
                camera_only=True,
                start_grasped=True,
                folder=folder,
            )
            self.assertEqual(_policy_views(row, Path(folder)), [b"top", b"side", b"front"])
        spec = json.loads(ask.call_args.args[2])
        self.assertEqual(spec["observation"]["remaining"], 12)
        self.assertEqual([s["action"] for s in spec["history"]], expected)
        self.assertGreater(min(spec["pad_history"][-1]["normal_n"]), 1)
        self.assertNotIn("waypoint_library", spec)
        self.assertNotIn("measurements", ask.call_args.args[2])
        self.assertEqual(_summary([row])["setup_steps"], 3)
        with self.assertRaisesRegex(ValueError, "separately"):
            _summary([row, original])
        _verify("handoff", row, None)
        row["trajectory"][0]["action"][-1] += 10
        with self.assertRaisesRegex(ValueError, "grasp"):
            _verify("changed", row, None)

    def test_grasped_cli_guards(self):
        args = ["run", "--task", TASK, "--model", "test/model", "--start-grasped"]
        with self.assertRaisesRegex(ValueError, "camera-only"):
            _options(parser().parse_args(args))
        args += ["--camera-only"]
        manifest = _options(parser().parse_args(args))
        self.assertTrue(manifest["start_grasped"])
        self.assertEqual(manifest["interface"], "servo")
        with self.assertRaisesRegex(ValueError, "servo"):
            _options(parser().parse_args([*args, "--interface", "joints"]))

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_photographed_position_and_speed_control_different_commands(self):
        it = cases(160, 1, "mujoco")
        matched, port, motion = islice(it, 0, 6, 2)
        self.assertLess(abs(matched[3]["estimated_port_mm"] - settings(160)[2]), 1)
        self.assertEqual(matched[2][6][:-1], motion[2][6][:-1])
        self.assertNotEqual(matched[2][6][-1], motion[2][6][-1])
        self.assertNotEqual(matched[2][6][:-1], port[2][6][:-1])
        self.assertEqual(replay(matched)["outcome"], "success")
        self.assertEqual(replay(port)["outcome"], "chute_contact")
        self.assertNotEqual(replay(motion)["outcome"], "success")
