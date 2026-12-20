"""Insertion history, contact load, visual observability and paired scoring."""

import json
import os
import unittest
from contextlib import closing

from lab.catalog import build
from lab.cli import _summary, _verify
from lab.core import Trial
from lab.experiment import decision_request, joint_library, run
from lab.keyhole_track import half_spacing, layout, offset
from lab.pads import PadFeedback

from examples.keyhole_track import FixedHeight, Policy, TouchProbe

TASK = "keyhole-track"


def change_height_at(seed, midpoint):
    """Reuse a single set of joint commands across both gate locations."""
    design = build(TASK, seed, 3)
    path = design.reference_skills["route"]
    for i in (3, 4):
        path[i] = (midpoint, *path[i][1:])
    with closing(Trial(design)) as t:
        commands = joint_library(t, privileged=True)
    return [v for k in design.reference for v in commands[k]]


class KeyholeTests(unittest.TestCase):
    def test_quartets_isolate_order_and_position(self):
        for first in range(8, 108, 4):
            group = range(first, first + 4)
            self.assertEqual(len({layout(i, 3)[:4] for i in group}), 1)
            self.assertEqual(len({(layout(i, 3)[4], offset(i)) for i in group}), 4)
            self.assertEqual(len({build(TASK, i, 3).prompt for i in group}), 1)
            windows = {offset(i) for i in group}
            width = 2 * (half_spacing(first) - 4 - 16)
            self.assertGreater(max(windows) - min(windows), width)
            if first >= 16:
                self.assertGreater(min(windows) * max(windows), 0)
            for i in (first, first + 2):
                order = layout(i, 3)[4] != layout(i + 1, 3)[4]
                position = offset(i) != offset(i + 1)
                self.assertNotEqual(order, position)

    def test_no_route_or_answer_in_text_state(self):
        public = []
        for i in (20, 21, 22, 23):
            with closing(Trial(build(TASK, i, 3))) as t:
                t.budget = 25
                t.pads = PadFeedback(t.model, t.dt)
                requests = [
                    decision_request(t, [], mode, None, camera_only=True)
                    for mode in ("servo", "joints")
                ]
                servo, joints = (json.loads(v[1]) for v in requests)
                self.assertNotIn("waypoint_library", servo)
                self.assertNotIn("route", joints["waypoint_library"])
                self.assertNotIn("measurements", servo["observation"])
                self.assertNotIn("passage", servo)
                public.append(requests)
        self.assertTrue(all(item == public[0] for item in public))

    def test_both_crossings_required_and_replay_checked(self):
        rows = [run(TASK, i, 3) for i in (20, 21)]
        self.assertEqual(_summary(rows)["pairs_solved"], 1)
        for row in rows:
            trace = row["passage"]
            self.assertEqual(trace["insertions"], 1)
            self.assertTrue(trace["engaged"])
            self.assertEqual(len(trace["crossings"]), 2)
            self.assertEqual(trace["gate_impulse_ns"], 0)
            self.assertFalse(row["physics"]["external"])
            self.assertAlmostEqual(row["support_loads"]["weight_n"], 0.226 * 9.81)
            self.assertLess(row["support_loads"]["max_relative_residual"], 0.01)
        actions = [step["action"] for step in rows[0]["trajectory"]]
        self.assertFalse(run(TASK, 20, 3, actions=actions[:-1])["success"])
        self.assertFalse(run(TASK, 20, 3, actions=actions[:5] + actions[-5:])["success"])
        self.assertEqual(run(TASK, 21, 3, actions=actions)["reason"], "gate_limit")
        rows[0]["passage"]["crossings"].clear()
        with self.assertRaisesRegex(ValueError, "passage"):
            _verify("tampered", rows[0], None)

    def test_gentle_but_sustained_jam_cannot_steer_the_key(self):
        actions = change_height_at(12, -7)
        self.assertTrue(run(TASK, 12, 3, actions=actions)["success"])
        for dt in (0.002, 0.001):
            wrong = run(TASK, 13, 3, actions=actions, dt=dt)
            self.assertEqual(wrong["reason"], "gate_limit")
            self.assertLess(wrong["passage"]["peak_gate_normal_n"], 20)
            self.assertGreaterEqual(wrong["passage"]["gate_impulse_ns"], 0.5)

    def test_pad_feedback_only_on_fixed_layouts(self):
        readings = []
        for seed in (0, 1):
            probe = TouchProbe()
            row = run(
                TASK, seed, 3, interface="joints", policy=probe, model="probe", rgb=False, calls=25
            )
            self.assertTrue(row["success"])
            self.assertFalse(row["rgb"])
            readings.append(probe.imbalance)
        self.assertLess(min(readings), 0.1)
        self.assertGreater(max(readings), 0.1)

    def test_blind_constant_height_control(self):
        for level in (1, 3):
            row = run(
                TASK,
                0,
                level,
                interface="joints",
                policy=FixedHeight(),
                model="fixed",
                rgb=False,
                calls=25,
            )
            self.assertEqual(row["success"], level == 1)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_front_frame_drives_position_estimate(self):
        import io

        import numpy as np
        from lab.cameras import cycles
        from lab.experiment import picture
        from PIL import Image

        for seed in (20, 21):
            with closing(Trial(build(TASK, seed, 3))) as t:
                frames = [picture(t, "detail")]
                if os.environ.get("BENCH_CYCLES") == "1":
                    frames.extend(cycles(t, ["detail"]))
                for frame in frames:
                    policy = Policy()
                    side = policy.choose_side(
                        {
                            "prompt": t.design.prompt,
                            "rgb_detail": np.asarray(Image.open(io.BytesIO(frame))),
                        }
                    )
                    self.assertEqual(side, layout(seed, 3)[4])
                    self.assertAlmostEqual(policy.midpoint, offset(seed), delta=2.8)
