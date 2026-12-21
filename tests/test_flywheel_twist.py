"""Crossed hidden parameters, offset rejection and a shared visual target."""

import json
import os
import unittest
from contextlib import closing
from io import BytesIO

import numpy as np
from lab.cameras import snapshot
from lab.cli import _summary
from lab.core import Trial
from lab.experiment import decision_request, picture, run
from lab.flywheel import BRAKES, INERTIAS, TwistPads, bearing, build, zero_offset
from PIL import Image

from examples.bayonet import sequence
from examples.flywheel import Grip, Reverse, Twist, relative_turn, release


class IndependentBearings(unittest.TestCase):
    def test_material_perturbation_preserves_inputs(self):
        baseline = None
        for seed, mu in ((36, 1.10), (84, 1.05), (108, 1.15)):
            self.assertEqual(bearing(seed), bearing(36))
            with closing(Trial(build(seed, 3))) as t:
                for side in ("left", "right"):
                    self.assertAlmostEqual(t.model.geom(f"pad_{side}").friction[0], mu)
                state = (snapshot(t), t.design.prompt)
                if baseline is None:
                    baseline = state
                self.assertEqual(state, baseline)

    def test_normal_impulse_probe_has_no_torque_input(self):
        history = [{}, {}, {}, {"downward_n": [0.5, 0.4]}, {}, {"normal_impulse_ns": [1.0, 0.97]}]
        self.assertEqual(Grip().identify(history), (True, True))
        history[-1]["normal_impulse_ns"] = [0.92, 0.9]
        self.assertEqual(Grip().identify(history), (True, False))

    def test_four_crossed_variants_and_shared_offset(self):
        for start in range(36, 132, 4):
            group = range(start, start + 4)
            self.assertEqual(len({bearing(s)[0] for s in group}), 1)
            self.assertEqual(
                {bearing(s)[1:] for s in group}, {(i, b) for i in INERTIAS for b in BRAKES}
            )
            self.assertEqual(len({zero_offset(s) for s in group}), 1)
            self.assertEqual(bool(zero_offset(start)), 60 <= start < 84)
            self.assertLessEqual(abs(zero_offset(start)), 1)
            for s in group:
                if start < 60:
                    self.assertEqual(bearing(s), bearing(s + 24))

    def test_public_inputs_identical_through_grasp(self):
        def approach(s):
            with closing(Trial(build(s, 3))) as t:
                t.pads = TwistPads(t, zero_offset(s))
                for cmd in sequence(0)[:3]:
                    t.act(cmd)
                spec = json.loads(
                    decision_request(t, [], "servo", [], camera_only=True, named_joints=True)[1]
                )
                self.assertNotIn("measurements", spec["observation"])
                self.assertNotIn("waypoint_library", spec)
                return snapshot(t), spec

        for start in (36, 60):
            expected = approach(start)
            for s in range(start + 1, start + 4):
                self.assertEqual(expected, approach(s))

    def test_same_index_opposite_turn(self):
        with closing(Trial(build(36, 3))) as a, closing(Trial(build(40, 3))) as b:
            for name in ("handle", "index"):
                np.testing.assert_array_equal(a.data.geom(name).xpos, b.data.geom(name).xpos)
            self.assertGreater(
                np.linalg.norm(a.data.geom("pointer").xpos - b.data.geom("pointer").xpos), 0.13
            )
            for eye in ("top", "side"):
                np.testing.assert_array_equal(a.data.camera(eye).xmat, b.data.camera(eye).xmat)

    @unittest.skipUnless(os.getenv("BENCH_RENDER"), "Requires MuJoCo OpenGL")
    def test_read_both_directions_from_actual_pixels(self):
        for seed in range(36, 60, 4):
            with closing(Trial(build(seed, 3))) as t:
                views = [
                    np.asarray(Image.open(BytesIO(picture(t, view)))) for view in ("top", "side")
                ]
                self.assertAlmostEqual(relative_turn(*views), bearing(seed)[0], delta=1)
        empty = np.zeros((512, 512, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "obscured"):
            relative_turn(empty, empty)

    def test_equal_duration_reversal_and_score(self):
        rows = []
        for seed in range(60, 64):
            target, i, drag = bearing(seed)
            truth = i == INERTIAS[1], drag == BRAKES[0]
            actions = [*sequence(0)[:3], *Reverse().probes(), *release(target, *truth)]
            row = run("flywheel", seed, 3, interface="servo", actions=actions)
            self.assertEqual(row["reason"], "success")
            self.assertEqual(Reverse().identify(row["pad_history"]), truth)
            self.assertLess(row["physics"]["peak_speed_ratio"], 1)
            rows.append(row)
        self.assertEqual(_summary(rows)["score"], 100)
        self.assertEqual(_summary(rows[:3])["score"], 0)
        self.assertEqual(_summary(rows[:3])["missing"], 1)
        self.assertEqual(
            _summary([*rows[:3], dict(rows[-1], success=False, reason="missed_index")])["score"], 0
        )
        with self.assertRaisesRegex(ValueError, "distinct Flywheel"):
            _summary([rows[0], dict(rows[1], seed=37)])

    def test_bias_changes_sensor_without_moving_wheel(self):
        actions = [*sequence(0)[:3], *Twist().probes()]

        def probe(seed):
            return run("flywheel", seed, 3, interface="servo", actions=actions)

        a, b = probe(36), probe(60)
        for key in ("trajectory", "scene", "physics", "coast", "final"):
            self.assertEqual(a[key], b[key])
        self.assertEqual(a["pad_history"][-1]["yaw_impulse_mnms"], -2)
        self.assertEqual(b["pad_history"][-1]["yaw_impulse_mnms"], -1)
