"""Domino contact masks, replay conditions and camera access."""

import io
import json
import unittest
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from lab import domino
from lab.catalog import build
from lab.cli import _logs, _options, _summary, _verify
from lab.core import Trial
from lab.experiment import run
from PIL import Image

from reasoning_bench.cli import parser

TASK = "domino-fork"
PROFILE = domino.PROFILE


class DominoTests(unittest.TestCase):
    def test_separate_materials_preserve_mass_and_arm(self):
        source = build(TASK, 2, 3)
        candidate = build(TASK, 2, 3)
        domino.configure(candidate)
        self.assertEqual(source.reference, candidate.reference)
        for key, path in candidate.skills.items():
            self.assertEqual([p[-1] for p in path], [p[-1] for p in source.skills[key]])
            self.assertEqual(path[1][2], 27)
            self.assertEqual(path[2][0] - path[0][0], 31 if key.endswith("right") else -31)
        with closing(Trial(source)) as old, closing(Trial(candidate)) as new:
            a, b = old.model, new.model
            self.assertEqual(b.neq, a.neq + 1)
            for jaw in ("jaw_left", "jaw_right"):
                np.testing.assert_allclose(b.jnt_solref[b.joint(jaw).id], [0.004, 1.0])
            for name in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "qpos0"):
                np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
            for field in ("geom_size", "geom_friction", "geom_solimp", "geom_solref"):
                for group in (1, 16):
                    np.testing.assert_array_equal(
                        getattr(a, field)[a.geom_contype == group],
                        getattr(b, field)[b.geom_contype == group],
                    )
            rigid, hand = b.geom_contype == 4, b.geom_contype == 8
            self.assertEqual(rigid.sum(), 36)
            self.assertEqual(hand.sum(), 36)
            for field in ("geom_bodyid", "geom_pos", "geom_quat", "geom_size"):
                np.testing.assert_array_equal(getattr(b, field)[rigid], getattr(b, field)[hand])
            self.assertTrue((b.geom_rgba[hand, 3] == 0).all())
            self.assertTrue((b.geom_solref[rigid, 0] == 0.001).all())
            self.assertTrue((b.geom_solref[hand, 0] == 0.004).all())
            masks = set(zip(b.geom_contype, b.geom_conaffinity, strict=True))
            pairs = {tuple(sorted((x, y))) for x, u in masks for y, v in masks if x & v or y & u}
            self.assertEqual(pairs, {(1, 4), (1, 16), (4, 4), (8, 16)})
            self.assertEqual(b.camera("detail").fovy[0], 29)
            for name in ("top", "side"):
                np.testing.assert_array_equal(a.camera(name).pos, b.camera(name).pos)

    def test_falling_tiles_at_two_steps_and_no_credit_for_wrong_branch(self):
        reference = run(TASK, 2, 3, interface="joints", domino_profile=PROFILE)
        commands = [s["action"] for s in reference["trajectory"]]
        self.assertEqual(len(commands), 12)
        fine = run(
            TASK, 2, 3, interface="joints", actions=commands, dt=0.001, domino_profile=PROFILE
        )
        for row, ms in ((reference, 0.5), (fine, 0.25)):
            self.assertTrue(row["success"])
            self.assertEqual(row["integration_ms"], ms)
            self.assertLess(row["physics"]["penetration_mm"], 0.6)
            self.assertGreater(row["normal_impulse_ns"], 0.001)
            self.assertLess(row["normal_impulse_ns"], 0.2)
            self.assertEqual(row["physics"]["warnings"], 0)
            counts = row["final"]["measurements"]["fallen_counts"]
            self.assertEqual(sorted(counts.values()), [0, 0, 0, 6, 6, 6])
        wrong = run(TASK, 2, 1, actions=["A_right"], domino_profile=PROFILE)
        self.assertFalse(wrong["success"])
        self.assertEqual(wrong["final"]["measurements"]["fallen_counts"]["A_right"], 4)

    def test_model_views_preserve_servo_boundary(self):
        for inspect in (False, True):
            with (
                self.subTest(inspect=inspect),
                patch("lab.experiment.picture", side_effect=lambda t, view: view.encode()),
                patch("lab.agents.ask", return_value=({"joints": []}, "stub")) as ask,
            ):
                row = run(
                    TASK,
                    2,
                    3,
                    model="test/model",
                    interface="servo",
                    named_joints=True,
                    domino_profile=PROFILE,
                    camera_only=True,
                    inspection=inspect,
                )
                expected = [b"top", b"side"] + ([b"detail"] if inspect else [])
                self.assertEqual(ask.call_args.args[-1], expected)
                spec = json.loads(ask.call_args.args[2])
                self.assertNotIn("measurements", spec["observation"])
                self.assertNotIn("waypoint_library", spec)
                self.assertFalse(spec["available"])
                self.assertEqual(_summary([row])["inspection"], inspect)
                _verify("example", row, None)
                with TemporaryDirectory() as tmp:
                    case = Path(tmp)
                    (case / "episode.json").write_text(json.dumps(row))
                    image = case / "observation-0-1.png"
                    image.write_bytes(b"side")
                    self.assertEqual(next(iter(_logs(case).values())), row)
                    image.write_bytes(b"top")
                    with self.assertRaisesRegex(ValueError, "camera hash"):
                        _logs(case)
                digests = row["calls"][0]["image_sha256"]
                for bad in ("invalid", digests[1], None):
                    tampered = deepcopy(row)
                    tampered["calls"][0]["image_sha256"][0] = bad
                    with self.assertRaisesRegex(ValueError, "camera"):
                        _summary([tampered])
                row["calls"][0]["image_sha256"].pop()
                with self.assertRaisesRegex(ValueError, "camera"):
                    _verify("example", row, None)

    def test_custom_rgb_routes(self):
        args = parser().parse_args(
            [
                "run",
                "--task",
                TASK,
                "--policy",
                "example:Policy",
                "--domino-profile",
                PROFILE,
                "--camera",
                "inspection",
                "--renderer",
                "cycles",
            ]
        )
        self.assertTrue(_options(args)["rgb"])

        def image(trial, view):
            buffer = io.BytesIO()
            Image.new("RGB", (2, 2), ({"top": 1, "side": 2, "detail": 3}[view], 0, 0)).save(
                buffer, "PNG"
            )
            return buffer.getvalue()

        class Policy:
            def act(self, obs):
                self.frames = {k: v[0, 0, 0] for k, v in obs.items() if k.startswith("rgb")}
                return "stop"

        policy = Policy()
        for inspect in (False, True):
            with patch("lab.experiment.picture", side_effect=image):
                row = run(
                    TASK,
                    2,
                    1,
                    model="custom/test",
                    policy=policy,
                    inspection=inspect,
                    domino_profile=PROFILE,
                )
            expected = {"rgb": 1}
            if inspect:
                expected.update(rgb_side=2, rgb_detail=3)
            self.assertEqual(policy.frames, expected)
            self.assertEqual(_summary([row])["inspection"], inspect)

    def test_cli_and_archive_identity(self):
        base = ["run", "--task", TASK, "--model", "test/model", "--camera", "inspection"]
        args = [*base, "--domino-profile", PROFILE]
        for flags in (base, [*args, "--images", "never"], [*args, "--task", "rack-sort"]):
            with self.assertRaises(ValueError):
                _options(parser().parse_args(flags))
        man = _options(parser().parse_args(args))
        self.assertTrue(man["inspection"] and man["rgb"])
        with self.assertRaisesRegex(ValueError, "domino-profile"):
            run("slot-turn", 0, 1, domino_profile=PROFILE, actions=[])
        stock = run(TASK, 0, 1, actions=[])
        candidate = run(TASK, 0, 1, actions=[], domino_profile=PROFILE)
        self.assertNotIn("domino_profile", stock)
        self.assertEqual(stock["integration_ms"], 2)
        self.assertNotEqual(stock["scene"], candidate["scene"])
        with self.assertRaisesRegex(ValueError, "separately"):
            _summary([stock, candidate])
        bad = deepcopy(candidate)
        bad["integration_ms"] = 2
        with self.assertRaisesRegex(ValueError, "integration step"):
            _verify("example", bad, None)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "run.json").write_text(json.dumps(man))
            case = folder / man["case_ids"][0]
            case.mkdir()
            (case / "episode.json").write_text(json.dumps(stock))
            with self.assertRaisesRegex(ValueError, "Domino Fork profile mismatch"):
                _logs(folder)
