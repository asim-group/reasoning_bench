"""Eccentric key insertion, orientation-dependent passage and independent views."""

import json
import os
import unittest
from contextlib import closing
from itertools import islice
from unittest.mock import patch

import numpy as np
from lab import keyhole_finish
from lab.cli import _verify
from lab.core import Trial
from lab.experiment import decision_request, joint_library, run
from lab.keyhole_track import build, eccentricity, half_spacing, layout, offset
from lab.pads import PadFeedback

from tools.check_turn_views import cases

TASK = "keyhole-track"


class TurnTests(unittest.TestCase):
    def test_quartets_change_only_physical_cues_at_reset(self):
        for first in range(128, 144, 4):
            replies = []
            configurations = set()
            for seed in range(first, first + 4):
                configurations.add((layout(seed, 3)[4], eccentricity(seed)))
                self.assertEqual(half_spacing(seed), 18)
                self.assertEqual(offset(seed), offset(first))
                with closing(Trial(build(TASK, seed, 3))) as t:
                    t.pads = PadFeedback(t.model, t.dt)
                    model = t.model
                    plate = model.geom(model.body("key").geomadr[0])
                    np.testing.assert_allclose(plate.size * 2000, [36, 24, 10])
                    self.assertAlmostEqual(plate.pos[1] * 1000, eccentricity(seed))
                    self.assertAlmostEqual(model.body("key").mass[0], 0.213)
                    replies.append(
                        [
                            decision_request(t, [], m, None, camera_only=True)
                            for m in ("servo", "joints")
                        ]
                    )
            self.assertEqual(configurations, {(-1, -5), (-1, 5), (1, -5), (1, 5)})
            self.assertTrue(all(x == replies[0] for x in replies))
            self.assertNotIn("waypoint_library", json.loads(replies[0][0][1]))
            self.assertNotIn("route", json.loads(replies[0][1][1])["waypoint_library"])

    def test_visible_hardware_has_no_dynamic_effect(self):
        with (
            patch.object(keyhole_finish, "fixture", return_value=""),
            patch.object(keyhole_finish, "grip", return_value=""),
        ):
            original = build(TASK, 64, 3)
        with closing(Trial(original)) as a, closing(Trial(build(TASK, 64, 3))) as b:
            self.assertGreater(b.model.ngeom, a.model.ngeom)
            for field in ("mass", "inertia", "ipos"):
                np.testing.assert_array_equal(
                    getattr(a.model.body("key"), field), getattr(b.model.body("key"), field)
                )

            def solids(m, attr):
                return getattr(m, attr)[(m.geom_contype != 0) | (m.geom_conaffinity != 0)]

            for attr in ("geom_size", "geom_type", "geom_pos"):
                np.testing.assert_array_equal(solids(a.model, attr), solids(b.model, attr))

    def test_turn_under_roof_then_restore_grip_orientation(self):
        row = run(TASK, 128, 3, interface="joints", rgb=False)
        self.assertTrue(row["success"])
        self.assertEqual(len(row["trajectory"]), 17)
        trace = row["passage"]
        for gate in trace["crossings"]:
            self.assertAlmostEqual(gate["yaw_deg"], 90, delta=0.2)
            self.assertAlmostEqual(gate["flange_x_mm"] - gate["x_mm"], 5, delta=0.2)
        self.assertEqual(trace["gate_impulse_ns"], 0.0)
        _verify("turn", row, None)
        trace["crossings"][1]["yaw_deg"] = 0
        with self.assertRaisesRegex(ValueError, "passage"):
            _verify("changed", row, None)

    def test_wrong_yaw_count_is_rejected_and_public_options_are_unchanged(self):
        with closing(Trial(build(TASK, 128, 3))) as t:
            public = joint_library(t)
            t.design.reference_yaw = {"route": (0,)}
            self.assertEqual(public, joint_library(t))
            with self.assertRaisesRegex(ValueError, "yaw"):
                joint_library(t, privileged=True)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_each_post_lift_view_controls_a_different_choice(self):
        real, flange, gates = islice(cases(128, "mujoco"), 0, 6, 2)
        a, b, c = (row[-1] for row in (real, flange, gates))
        self.assertEqual(a["sill_side"], b["sill_side"])
        self.assertEqual(a["estimate_mm"], c["estimate_mm"])
        self.assertEqual(a["estimate_mm"], -b["estimate_mm"])
        self.assertEqual(a["sill_side"], -c["sill_side"])
        self.assertEqual(real[4][:5], flange[4][:5])
        self.assertEqual(real[4][:5], gates[4][:5])
