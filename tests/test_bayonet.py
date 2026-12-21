import json
import unittest
from contextlib import closing

import numpy as np
from lab.bayonet import build, layout
from lab.core import Trial
from lab.experiment import decision_request, run

from examples.bayonet import bearing, sequence


def play(seed, angle, depth=14, dt=0.002):
    return run("bayonet", seed, 3, actions=sequence(angle, depth), dt=dt, interface="servo")


class BayonetTests(unittest.TestCase):
    def test_matched_mechanics_and_servo_inputs(self):
        for seed in range(32, 44, 2):
            s, a, k = layout(seed, 3)
            t, b, j = layout(seed + 1, 3)
            self.assertEqual((s, k, abs(a - b)), (t, j, 20))
        with closing(Trial(build(32, 3))) as left, closing(Trial(build(33, 3))) as right:
            for key in ("geom_size", "geom_pos", "geom_quat", "geom_friction", "jnt_stiffness"):
                np.testing.assert_array_equal(getattr(left.model, key), getattr(right.model, key))
            self.assertFalse(np.array_equal(left.model.geom_matid, right.model.geom_matid))

            def spec(t):
                return json.loads(decision_request(t, [], "servo", [], camera_only=True)[1])

            self.assertEqual(spec(left), spec(right))
            self.assertNotIn("measurements", spec(left)["observation"])
            self.assertEqual([], spec(left)["available"])

    def test_two_loaded_pins_after_withdrawal(self):
        for seed, angle in [(0, 45), (1, -45), (32, -49), (33, -29)]:
            row = play(seed, angle)
            self.assertTrue(row["success"], row["reason"])
            self.assertGreaterEqual(row["lock"]["longest_hold_ms"], 250)
            self.assertGreater(min(row["lock"]["pocket_normal_n"]), 0.05)
            self.assertGreaterEqual(row["final"]["tip_mm"][2], 180)
            self.assertNotIn("165 mm", row["prompt"])
            self.assertFalse(row["physics"]["external"])

    def test_incorrect_motion_cannot_score(self):
        self.assertEqual(play(1, 45)["reason"], "wrong_stop")
        for seed, angle in [(32, -29), (33, -49)]:
            self.assertEqual(play(seed, angle)["reason"], "wrong_pocket")
        self.assertFalse(play(0, 45, 4)["success"])

    def test_requires_camera_and_direct_joints(self):
        for interface, camera in (("hybrid", True), ("joints", True), ("servo", False)):
            with self.assertRaisesRegex(ValueError, "servo --camera-only"):
                run(
                    "bayonet", 0, 3, interface=interface, rgb=True, model="test", camera_only=camera
                )
        with self.assertRaisesRegex(ValueError, "Invalid Bayonet joint"):
            run("bayonet", 0, 3, interface="servo", actions=[[0] * 8])

    def test_no_direction_default(self):
        with self.assertRaisesRegex(ValueError, "teal"):
            bearing(np.zeros((512, 512, 3), dtype=np.uint8))
