"""Reversing Rail tests for hidden drive feedback and single delivery."""

import json
import unittest
from contextlib import closing
from unittest.mock import patch

import numpy as np
from lab.cameras import snapshot
from lab.cli import _summary
from lab.core import Trial
from lab.experiment import _public_state, run, sense, servo_observation
from lab.reversing_rail import Journey, build, layout

from examples.reversing_rail import Gentle, Policy, read_drive


def camera(x):
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    rgb[233:261, 228 + x : 284 + x, 2] = 100
    return rgb


def commands(seed, *, flipped=False):
    pilot = Policy()
    prompt = build(seed, 3).prompt
    side = camera((14 if layout(seed)[1] > 0 else -14) * (-1 if flipped else 1))
    return [pilot.act({"prompt": prompt, "rgb_side": side}) for _ in range(7)]


class ReversingRailTests(unittest.TestCase):
    def test_matched_mechanism_and_hidden_sign(self):
        for seed in range(0, 40, 2):
            x, ratio, depth = layout(seed)
            self.assertEqual(layout(seed + 1), (x, -ratio, depth))
            self.assertLessEqual(abs(x / ratio), 125)
            self.assertEqual(build(seed, 3).prompt, build(seed + 1, 3).prompt)
        with self.assertRaises(ValueError):
            layout(-1)

    def test_probe_reveals_sign_in_view_with_unchanged_arm_telemetry(self):
        results = []
        for seed in (0, 1):
            with closing(Trial(build(seed, 3))) as t:
                self.assertEqual(t.model.nu, 9)
                self.assertEqual(t.model.neq, 2)
                self.assertEqual(t.data.ncon, 0)
                self.assertAlmostEqual(t.model.body("cart").mass[0], 0.26)
                self.assertAlmostEqual(t.model.body("driver").mass[0], 0.12)
                self.assertFalse(t.design.skills)
                t.on_step = Journey(t, 3, None)
                views, feedback = [], []
                for action in [None, *commands(seed)[:4]]:
                    if action is not None:
                        t.act(action)
                    views.append(json.dumps(snapshot(t), sort_keys=True))
                    feedback.append((_public_state(sense(t), True), servo_observation(t)))
                self.assertNotIn("measurements", feedback[-1][0])
                self.assertLess(t.on_step.deflection, 1e-5)
                self.assertFalse(t.external)
                self.assertAlmostEqual(t.data.qpos[0] / t.data.qpos[2], layout(seed)[1], places=4)
                self.assertAlmostEqual(1000 * t.data.qpos[2], 12, delta=0.2)
                results.append((views, feedback))
        (a, first), (b, second) = results
        self.assertEqual(first, second)
        self.assertEqual(a[:4], b[:4])
        self.assertNotEqual(a[4], b[4])

    def test_first_release_commits_the_only_delivery(self):
        for dt in (0.002, 0.001):
            outcomes = []
            for seed in (0, 1):
                good = commands(seed)
                wrong = commands(seed, flipped=True)
                self.assertEqual(good[:4], wrong[:4])
                for path, success in ((good, True), (wrong + good, False)):
                    r = run("reversing-rail", seed, 3, actions=path, dt=dt, interface="servo")
                    self.assertEqual(len(r["trajectory"]), 7)
                    self.assertEqual(r["reason"], "success" if success else "missed_delivery")
                    self.assertEqual(r["success"], success)
                    self.assertLess(r["journey"]["peak_link_error_mm"], 0.01)
                    self.assertEqual(r["physics"]["warnings"], 0)
                    self.assertFalse(r["physics"]["external"])
                    if success:
                        self.assertGreaterEqual(r["journey"]["longest_hold_ms"], 250)
                        outcomes.append(r)
            self.assertEqual(_summary(outcomes)["score"], 100)
            self.assertEqual(_summary(outcomes[:1])["score"], 0)

    def test_actor_reads_displacement_and_reuses_timing(self):
        for pixels, ratio in ((11, 0.8), (14, 1), (17, 1.25)):
            for sign in (-1, 1):
                self.assertEqual(read_drive(camera(sign * pixels)), sign * ratio)
        for side in (-1, 1):
            policy = Gentle()
            obs = {"prompt": build(0, 3).prompt, "rgb_side": camera(0)}
            actions = [policy.act(obs) for _ in range(4)]
            obs["rgb_side"] = camera(2 * side)
            actions.extend([policy.act(obs), policy.act(obs)])
            self.assertEqual([a[-1] for a in actions], [560, 430, 260, 450, 1480, 110])
            self.assertEqual(policy.act(obs), "stop")
        with self.assertRaises(ValueError):
            read_drive(camera(0))

    def test_servo_cannot_request_ik_or_hidden_state(self):
        for interface, camera in (("joints", True), ("hybrid", True), ("servo", False)):
            with self.assertRaisesRegex(ValueError, "servo --camera-only"):
                run(
                    "reversing-rail",
                    0,
                    3,
                    interface=interface,
                    model="test",
                    rgb=True,
                    camera_only=camera,
                )
        with patch("lab.experiment.picture", return_value=b"top"), patch("lab.agents.ask") as ask:
            ask.return_value = ({"skills": [], "joints": []}, "test")
            run("reversing-rail", 0, 3, model="test", interface="servo", rgb=True, camera_only=True)
            spec = ask.call_args.args[2]
            for field in ("waypoint_library", "driver_mm", "cart_mm", "swing_deg", "scene_sha256"):
                self.assertNotIn(field, spec)
            self.assertIn("jacobian_mm_rad_per_rad", spec)
