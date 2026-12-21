"""The segmented Panda palm must preserve policy inputs and archived contact profiles."""

import json
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from lab import palm
from lab.catalog import TASKS, build
from lab.cli import _logs, _options, _summary, _verify
from lab.core import Trial
from lab.experiment import run
from lab.scale_optics import ScaleLens

from reasoning_bench.cli import parser
from tools.check_palm import measure

ARCHIVE = Path(__file__).parents[1] / "docs/research/trials/planar-astra-cycles-001"


class PalmTests(unittest.TestCase):
    def test_grid_clipping_includes_interior_and_crossings(self):
        triangles = np.array([[[1, -3, -3], [1, 4, -3], [1, 0, 5]]], dtype=float)
        vertices = palm._vertices(triangles, (0,), (0,))
        self.assertIn([1, 0, 0], vertices.tolist())
        self.assertIn([1, 0, -3], vertices.tolist())
        self.assertIn([1, 2.5, 0], vertices.tolist())
        self.assertEqual(len(palm.pieces()), 34)

    def test_flanks_and_seams(self):
        positions = [(-48, 34), (-25, 22), (45, 36), (32, 34), (-49, 32), (0, 31), (-40, 44)]
        self.assertGreater(min(measure(None, positions)), 4)
        self.assertLess(max(abs(measure(palm.PROFILE, positions))), 0.05)

    def test_only_palm_collision_geometry_changes(self):
        design = build("scale-transfer", 208, 3)
        with (
            closing(Trial(design)) as old,
            closing(Trial(replace(design, palm_profile=palm.PROFILE))) as new,
        ):
            self.assertNotEqual(old.scene_hash, new.scene_hash)
            a, b = old.model, new.model
            self.assertEqual(b.ngeom - a.ngeom, 33)
            for key in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "actuator_gainprm"):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
            for pad in ("pad_left", "pad_right"):
                for key in ("pos", "size", "friction", "solref", "solimp"):
                    np.testing.assert_array_equal(
                        getattr(a.geom(pad), key), getattr(b.geom(pad), key)
                    )
            ids = np.flatnonzero((b.geom_bodyid == b.body("hand").id) & new._is_arm)
            self.assertEqual(len(ids), 34)
            self.assertTrue((b.geom_rgba[ids, 3] == 0).all())
            self.assertTrue((b.geom_conaffinity[ids] == 3).all())
            for view in ("top", "side", "end"):
                base, fitted = ScaleLens(old, view, 8), ScaleLens(new, view, 8)
                self.assertEqual(base.snapshot(old), fitted.snapshot(new))
                for lens in (base, fitted):
                    self.assertEqual(len(base.ids), len(lens.ids))
                    self.assertTrue(all(lens.items[i]["rgba"][3] for i in lens.ids))

    def test_missed_stroke_is_not_awarded_a_solve(self):
        row = json.loads((ARCHIVE / "scale-transfer-0210/episode.json").read_bytes())
        actions = [step["action"] for step in row["trajectory"]]
        old = run("scale-transfer", 210, 3, actions=actions, interface="servo")
        self.assertEqual(old["reason"], "overload")
        self.assertNotIn("palm_profile", old)
        new = run(
            "scale-transfer", 210, 3, actions=actions, interface="servo", palm_profile=palm.PROFILE
        )
        self.assertEqual(new["reason"], "plan_ended")
        self.assertFalse(new["success"])
        self.assertTrue(new["transfer"]["lifted"])
        self.assertIsNone(new["transfer"]["release_gap_mm"])
        self.assertEqual(_summary([new])["palm_profile"], palm.PROFILE)
        with self.assertRaisesRegex(ValueError, "separately"):
            _summary([old, new])

    def test_cli_and_replay_profile_guards(self):
        for task in TASKS:
            palm.validate(palm.PROFILE, task, 2)
        args = [
            "run",
            "--task",
            "scale-transfer",
            "--model",
            "test/model",
            "--camera-only",
            "--palm-profile",
            palm.PROFILE,
            "--seeds",
        ]
        manifest = _options(parser().parse_args([*args, "144"]))
        self.assertEqual(manifest["palm_profile"], palm.PROFILE)
        with self.assertRaisesRegex(ValueError, "Planar"):
            _options(parser().parse_args([*args, "143"]))
        for task, profile in (("bayonet", palm.PROFILE), ("twin-pin", "unknown")):
            with self.assertRaisesRegex(ValueError, "palm-profile"):
                run(task, 208, 3, actions=[], palm_profile=profile)
        row = run("twin-pin", 2, 3, actions=[], palm_profile=palm.PROFILE)
        _verify("twin-pin-0002", row, None)
        del row["palm_profile"]
        with self.assertRaisesRegex(ValueError, "scene"):
            _verify("twin-pin-0002", row, None)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run.json").write_text(json.dumps(manifest))
            case = root / manifest["case_ids"][0]
            case.mkdir()
            (case / "episode.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Palm profile"):
                _logs(root)
