"""Verify passive payload motion, public observations and dynamic limits."""

import json
import os
import unittest
from contextlib import closing

import numpy as np
from lab import cameras
from lab.catalog import build
from lab.cli import _summary, _verify
from lab.core import Trial
from lab.experiment import decision_request, joint_library, picture, run, sense
from lab.inertial_trim import layout, result
from lab.pads import PadFeedback

from examples.inertial_trim import Policy

TASK = "inertial-trim"


class InertialTrimTests(unittest.TestCase):
    def test_camera_ablation_preserves_physical_cases(self):
        for i in range(24, 48):
            narrow, wide = (build(TASK, seed, 3) for seed in (i, i + 24))
            self.assertEqual(narrow.world, wide.world)
            self.assertEqual(narrow.prompt, wide.prompt)
            self.assertEqual(narrow.reference_skills, wide.reference_skills)
            self.assertEqual(narrow.cameras["detail"], wide.cameras["detail"])
            self.assertEqual(wide.cameras["top"]["fovy"], "62")
        # A recorded direct joint sweep put the tool near X = -322 mm.
        with closing(Trial(build(TASK, 48, 3))) as t:
            camera = t.data.camera("top")
            for x in (-0.42, 0.42):
                position = [x, 0.075, 0.14]
                local = camera.xmat.reshape(3, 3).T @ (position - camera.xpos)
                self.assertLess(max(abs(local[:2])), -local[2] * np.tan(np.deg2rad(31)))

    def test_paired_conditions_and_targets(self):
        for level in (1, 2, 3):
            for start in range(0, 144, 24):
                settings = [layout(i, level) for i in range(start, start + 24)]
                self.assertEqual(len(set(settings)), 24)
                self.assertEqual(len({s[0] for s in settings}), 1)
                for a, b in zip(settings[::2], settings[1::2], strict=True):
                    self.assertEqual(a[:2], b[:2])
                    self.assertNotEqual(a[2:], b[2:])

    def test_indistinguishable_lift_then_different_response(self):
        fingerprints = []
        readings = []
        for seed in (0, 1, 4, 5):
            with closing(Trial(build(TASK, seed, 3))) as t:
                t.pads = PadFeedback(t.model, t.dt, moment_data=t.data)
                t.budget = 20
                history = []
                library = joint_library(t)
                for command in library["lift"]:
                    t.act(command)
                    history.append({"action": command, "after": sense(t)})
                servo, joints = (
                    decision_request(t, history, mode, None, camera_only=True)
                    for mode in ("servo", "joints")
                )
                public = json.loads(servo[1])
                self.assertNotIn("waypoint_library", public)
                self.assertNotIn("measurements", servo[1])
                self.assertNotIn("rail_trace", servo[1])
                self.assertIn("waypoint_library", joints[1])
                self.assertEqual(sense(t)["measurements"].keys(), {"carrier"})
                self.assertLess(abs(t.data.joint("rail").qpos[0]), 1e-6)
                snapshot = cameras.snapshot(t)
                self.assertFalse(any(item["body"] == "slider" for item in snapshot["objects"]))
                fingerprints.append((servo, joints, snapshot))
                t.act([*library["move_60"][0][:-1], 240])
                sample = json.loads(decision_request(t, history, "servo", None)[1])
                readings.append(sample["pad_history"][-1]["moment_y_nm"])
        self.assertTrue(all(v == fingerprints[0] for v in fingerprints))
        self.assertEqual(len(set(readings)), 4)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_paired_rgb_after_lift_and_ruler_framing(self):
        frames = []
        for seed in (24, 25):
            with closing(Trial(build(TASK, seed, 3))) as t:
                t.budget = 20
                for command in joint_library(t)["lift"]:
                    t.act(command)
                camera = t.data.camera("detail")
                mat = camera.xmat.reshape(3, 3)
                for x in (-0.077, 0.077):
                    position = [x, layout(seed, 3)[0] / 1000 - 0.032, 0.003]
                    local = mat.T @ (position - camera.xpos)
                    self.assertLess(max(abs(local[:2])), -local[2] * np.tan(np.deg2rad(12)))
                views = list(t.design.cameras)
                frames.append([picture(t, v) for v in views])
                if os.environ.get("BENCH_CYCLES") == "1":
                    frames[-1].extend(cameras.cycles(t, views))
        for index, (a, b) in enumerate(zip(*frames, strict=True)):
            self.assertTrue(a == b, f"Paired lift image differs in view {index}")

    def test_contact_equilibrium_and_replay(self):
        rows = [
            run(
                TASK, i, 3, model="public", policy=Policy(), interface="joints", calls=20, rgb=False
            )
            for i in (24, 25)
        ]
        summary = _summary(rows)
        self.assertEqual(summary["pairs_solved"], 1)
        self.assertEqual(len(summary["rail_loads"]), 2)
        for row in rows:
            self.assertEqual(row["integration_ms"], 0.25)
            rail = row["rail_trace"]
            loads = row["support_loads"]
            self.assertAlmostEqual(loads["weight_n"], 0.260 * 9.81)
            self.assertLess(loads["max_relative_residual"], 0.01)
            self.assertLess(rail["peak_tilt_deg"], 1.5)
            self.assertGreater(rail["final_mm"], 24)
            self.assertLess(rail["peak_speed_m_s"], 0.8)
            self.assertFalse(row["physics"]["external"])
            x = row["final"]["measurements"]["carrier"][0]
            expected = 50 + 100 * (x + rail["final_mm"] / 2) / 120
            self.assertAlmostEqual(result(row)["load_percent"], expected, delta=0.1)
        actions = [step["action"] for step in rows[0]["trajectory"]]
        legacy = run(TASK, 24, 3, actions=actions, replay_integration_ms=0.5)
        self.assertEqual(legacy["integration_ms"], 0.5)
        self.assertTrue(legacy["success"])
        with self.assertRaisesRegex(ValueError, "integration step"):
            run(TASK, 24, 3, actions=actions, replay_integration_ms=1)
        self.assertFalse(run(TASK, 25, 3, actions=actions)["success"])
        self.assertFalse(run(TASK, 24, 3, actions=actions[:-1])["success"])
        rows[0]["rail_trace"]["final_mm"] = 0
        with self.assertRaisesRegex(ValueError, "rail_trace"):
            _verify("tampered", rows[0], None)

    def test_overspeed_and_gravity_shortcut(self):
        with closing(Trial(build(TASK, 26, 3))) as t:
            lib = joint_library(t)
            t.arm.ik.scratch.qpos[t.arm.axes] = lib["lift"][-1][:7]
            q = t.arm.solve([0, -0.085, 0.195], np.deg2rad(-5.197))
        fast = lib["lift"] + lib["move_-100"] + [[*lib["move_100"][0][:-1], 200]]
        row = run(TASK, 1, 3, actions=fast)
        self.assertEqual(row["reason"], "rail_limit")
        self.assertGreater(row["rail_trace"]["peak_speed_m_s"], 0.8)
        tilted = lib["lift"] + [[*q.round(6).tolist(), 34, 1400]]
        row = run(TASK, 26, 3, actions=tilted)
        self.assertEqual(row["reason"], "tilt_limit")
        self.assertGreater(row["rail_trace"]["peak_tilt_deg"], 1.5)
        self.assertLess(row["rail_trace"]["peak_speed_m_s"], 0.1)
