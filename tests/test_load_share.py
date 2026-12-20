"""Transfer, sensing and anti-shortcut checks for the free bearing."""

import io
import json
import os
import unittest
from contextlib import closing

import numpy as np
from lab import cameras
from lab.catalog import build
from lab.cli import _summary
from lab.core import Trial
from lab.experiment import decision_request, joint_library, picture, run, sense
from lab.load_share import _layout, result
from lab.pads import PadFeedback
from PIL import Image

from examples.load_share import Policy
from tools.measure_load_share import comparisons, sweep

TASK = "load-share"


class LoadShareTests(unittest.TestCase):
    def test_crossed_groups_change_goal_mass_and_side_independently(self):
        for start in range(4, 164, 16):
            quartet = [_layout(i, 3) for i in range(start, start + 4)]
            self.assertEqual(len({r[:5] for r in quartet}), 1)
            self.assertEqual(quartet[0][5], quartet[1][5])
            self.assertEqual(len({round(sum(r[5:]), 2) for r in quartet}), 2)
            for i, original in enumerate(quartet, start):
                goal = _layout(i + 4, 3)
                self.assertEqual(original[:3] + original[4:], goal[:3] + goal[4:])
                self.assertGreater(goal[3], original[3])
                twin = _layout(i + 8, 3)
                self.assertEqual(original[:4] + original[5:], twin[:4] + twin[5:])
                self.assertEqual(original[4], -twin[4])

    def test_no_answer_in_the_public_squeeze_or_template_geometry(self):
        fingerprints = []
        readings = []
        for seed in (4, 5, 6, 7, 12):
            with closing(Trial(build(TASK, seed, 3))) as t:
                t.pads = PadFeedback(t.model, t.dt, moment_data=t.data)
                t.budget = 30
                history = []
                lift = joint_library(t)["lift_beam"]
                for action in lift[:4]:
                    t.act(action)
                    history.append({"action": action, "after": sense(t)})
                servo, joints = (
                    decision_request(t, history, mode, None) for mode in ("servo", "joints")
                )
                self.assertNotIn("waypoint_library", servo[1])
                self.assertNotIn("waypoint_xyz_mm", servo[1])
                self.assertIn("waypoint_xyz_mm", joints[1])
                fingerprints.append((servo, joints, cameras.snapshot(t)["frames"]))
                t.act(lift[4])
                public = json.loads(decision_request(t, history, "servo", None)[1])
                sample = public["pad_history"][-1]
                readings.append((sum(sample["downward_n"]), sample["moment_y_nm"]))
        self.assertTrue(all(v == fingerprints[0] for v in fingerprints))
        self.assertEqual(len(set(readings)), len(readings))

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_same_pixels_at_squeeze(self):
        frames = []
        for seed in (4, 5):
            with closing(Trial(build(TASK, seed, 3))) as t:
                for action in joint_library(t)["lift_beam"][:4]:
                    t.act(action)
                views = ["top", "side"]
                frames.append([picture(t, v) for v in views])
                if os.environ.get("BENCH_CYCLES") == "1":
                    frames[-1].extend(cameras.cycles(t, views))
        for i, (left, right) in enumerate(zip(*frames, strict=True)):
            if left != right:
                delta = abs(
                    np.asarray(Image.open(io.BytesIO(left)), dtype=int)
                    - np.asarray(Image.open(io.BytesIO(right)), dtype=int)
                )
                self.fail(
                    f"Camera {i}: {np.any(delta, axis=2).sum()} differing pixels, max delta {delta.max()}"
                )

    def test_sampled_equilibria_are_disjoint(self):
        rows = [sweep((i, 0.002, [59, 69, 87])) for i in (4, 5, 8)]
        differences = comparisons(rows)
        self.assertEqual({d["changed"] for d in differences}, {"ballast", "goal"})
        self.assertTrue(all(not d["common_distances_mm"] for d in differences))

    def test_public_estimator_and_replay_against_changed_load_or_target(self):
        rows = [
            run(
                TASK, i, 3, model="public", policy=Policy(), interface="joints", calls=30, rgb=False
            )
            for i in (4, 5)
        ]
        summary = _summary(rows)
        self.assertEqual(summary["score"], 100)
        self.assertEqual(len(summary["pier_loads"]), 2)
        actions = [step["action"] for step in rows[0]["trajectory"]]
        fine = run(TASK, 4, 3, actions=actions, dt=0.001)
        for row in [*rows, fine]:
            self.assertTrue(row["success"])
            self.assertLessEqual(abs(result(row)["error_pp"]), 0.8)
            self.assertFalse(row["physics"]["warnings"])
            self.assertFalse(row["physics"]["external"])
        for other in (5, 8):
            wrong = run(TASK, other, 3, actions=actions)
            self.assertFalse(wrong["success"])
            self.assertGreater(abs(result(wrong)["error_pp"]), 0.8)
