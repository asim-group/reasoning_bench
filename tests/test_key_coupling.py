"""A separate Panda linkage condition for the enclosed, transient-sensing key."""

import json
import unittest
from contextlib import closing
from pathlib import Path

from lab.core import Trial
from lab.experiment import decision_request, joint_options, sense
from lab.keyhole_track import build, coupled, enclosed, layout, transient
from lab.pads import TransientPads

from tools.check_key_coupling import TASK, reference, replay, travel_test

ARCHIVE = (
    Path(__file__).resolve().parents[1]
    / "docs/research/trials/key-feel-servo-003/keyhole-track-0193/episode.json"
)


class CouplingTests(unittest.TestCase):
    def test_only_new_series_uses_linkage(self):
        for seed in (128, 160, 192, 193, 207, 223, 240):
            self.assertFalse(coupled(seed))
            self.assertFalse(build(TASK, seed, 3).coupled_jaws)
        for seed in range(224, 240):
            self.assertTrue(coupled(seed) and transient(seed) and enclosed(seed))
            for level in (1, 2, 3):
                old = build(TASK, seed - 32, level)
                new = build(TASK, seed, level)
                self.assertEqual(layout(seed, level), layout(seed - 32, level))
                self.assertTrue(new.coupled_jaws)
                for k in (
                    "world",
                    "cameras",
                    "prompt",
                    "sensor_profile",
                    "concealed_bodies",
                    "reference_skills",
                    "reference_yaw",
                ):
                    self.assertEqual(getattr(old, k), getattr(new, k))
        with closing(Trial(build(TASK, 193, 3))) as t:
            self.assertEqual(t.scene_hash, json.loads(ARCHIVE.read_bytes())["scene"])
            self.assertEqual(t.model.neq, 0)
        with closing(Trial(build(TASK, 225, 3))) as t:
            self.assertEqual(t.model.neq, 1)
            self.assertEqual(t.model.equality("finger_mimic").data[1], 1.0)

    def test_passive_linkage_and_stops_under_asymmetric_load(self):
        for dt in (0.001, 0.0005):
            old = travel_test(193, dt)
            new = travel_test(225, dt)
            self.assertGreater(old["max_overtravel_mm"], 0.8)
            self.assertLess(new["max_overtravel_mm"], 0.02)
            left, right = new["static_jaws_mm"]
            self.assertLess(abs(left - right), 0.02)
            self.assertGreater(right, 39.99)

    def test_gate_twins_share_the_same_public_lift(self):
        requests = []
        for seed in range(224, 228):
            with closing(Trial(build(TASK, seed, 3))) as t:
                t.budget = 25
                t.pads = TransientPads(t.model, t.dt)
                history = []
                for action in joint_options(t)["waypoint_library"]["lift"]:
                    t.act(action)
                    history.append({"action": action, "after": sense(t)})
                role, payload, _ = decision_request(t, history, "servo", None, camera_only=True)
                self.assertIn("transient_downward_n", role)
                self.assertNotIn("measurements", json.loads(payload)["observation"])
                requests.append(payload)
        self.assertEqual(len(set(requests)), 1)

    def test_frozen_reference_and_servo_replay(self):
        witness = reference()
        attempted = [s["action"] for s in json.loads(ARCHIVE.read_bytes())["trajectory"]]
        for dt in (0.001, 0.0005):
            for actions, expected in ((witness, "success"), (attempted, "gate_limit")):
                row = replay(225, dt, actions)
                self.assertEqual(row["outcome"], expected)
                self.assertEqual(row["passage"]["insertions"], 1)
                self.assertEqual(row["max_overtravel_mm"], 0)
                self.assertLess(row["max_jaw_difference_mm"], 0.1)
                self.assertFalse(row["physics"]["warnings"] or row["physics"]["external"])
                self.assertLess(row["physics"]["peak_speed_ratio"], 1)
                if expected == "success":
                    self.assertEqual(len(row["passage"]["crossings"]), 2)
                    self.assertEqual(row["passage"]["gate_impulse_ns"], 0)
                else:
                    self.assertEqual(row["executed"], 18)
                    self.assertGreaterEqual(row["passage"]["gate_impulse_ns"], 0.5)
