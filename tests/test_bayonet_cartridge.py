"""Verify that the concealed second gate also selects the deeper seat."""

import unittest
from contextlib import closing
from unittest.mock import patch

import numpy as np
from lab.bayonet import build
from lab.bayonet_load import fixture, pad_friction, pattern
from lab.cameras import snapshot
from lab.core import Trial
from lab.experiment import decision_request, run

from examples.bayonet import Cartridge, PressSweep, TwoPads


class CartridgeTests(unittest.TestCase):
    def test_one_sided_downward_pull_is_not_a_two_pad_jam(self):
        pull = {"normal_n": [16.7, 0.0], "downward_n": [2.1, 0.0]}
        jam = {"normal_n": [16.4, 1.2], "downward_n": [-3.1, -0.2]}
        self.assertTrue(Cartridge().blocked(pull))
        self.assertFalse(TwoPads().blocked(pull))
        self.assertTrue(TwoPads().blocked(jam))
        self.assertTrue(TwoPads().blocked({**pull, "downward_n": [-1.0, 0]}))

    def test_paired_second_gate_with_balanced_first_gate_spring_and_pad(self):
        for start in range(224, 288, 16):
            crossed = set()
            for seed in range(start, start + 16, 2):
                self.assertEqual(pattern(seed) ^ pattern(seed + 1), 2)
                self.assertEqual(fixture(seed), fixture(seed + 1))
                self.assertEqual(pad_friction(seed), pad_friction(seed + 1))
                for member in (seed, seed + 1):
                    crossed.add((pattern(member), fixture(member)[3], pad_friction(member)))
            self.assertEqual(len(crossed), 16)

    def test_equal_observations_and_opposite_load_bearing_faces(self):
        observations = []
        for seed in (224, 225):
            with closing(Trial(build(seed, 3))) as t:
                m = t.model
                observations.append(
                    (snapshot(t), decision_request(t, [], "servo", [], camera_only=True)[1])
                )
                self.assertIn("second obstruction rises", t.design.prompt)
                self.assertNotIn("Teal seats at 4.5", t.design.prompt)
                gate = m.geom("gate0_1")
                high = gate.pos[2] + gate.size[2] < 0.086
                self.assertEqual(high, bool(pattern(seed) & 2))
                for i in range(2):
                    for j in range(4):
                        for label, colour, height in [
                            ("deep", "teal" if high else "silver", 0.091),
                            ("pocket", "silver" if high else "teal", 0.095),
                        ]:
                            face = m.geom(f"{label}{i}_{j}")
                            mark = m.geom(f"{colour}{i}_{j}")
                            self.assertEqual(face.group[0], 5)
                            self.assertEqual(face.contype[0], 1)
                            self.assertEqual(mark.contype[0], 0)
                            self.assertEqual(mark.conaffinity[0], 0)
                            np.testing.assert_array_equal(mark.pos[:2], face.pos[:2])
                            self.assertAlmostEqual(face.pos[2] - face.size[2], height)
                            self.assertAlmostEqual(mark.pos[2] + mark.size[2], 0.1)
        self.assertEqual(*observations)

    @patch("examples.bayonet.bearing", return_value=-68)
    def test_identical_probe_then_opposite_final_angles(self, _):
        def commands(policy, second):
            plan = []
            for step in range(20):
                n = second if step == 7 else 8
                obs = {"rgb": None, "pad_history": [{"normal_n": [n, n], "downward_n": [-1, -1]}]}
                action = policy.act(obs)
                if action == "stop":
                    return plan
                plan.append(action)
            self.fail("Budget exhausted")

        high, low = [commands(Cartridge(), n) for n in (9, 8)]
        self.assertEqual(high[:7], low[:7])
        self.assertNotEqual(high[7], low[7])
        self.assertAlmostEqual(np.rad2deg(low[-1][6] - high[-1][6]), 20)
        self.assertEqual(commands(PressSweep(), 9), commands(PressSweep(), 8))

    @patch("examples.bayonet.bearing", return_value=-68)
    def test_one_fixed_path_seats_on_both_but_misses_the_load_on_one(self, _):
        policy = PressSweep()
        obs = {"rgb": None, "pad_history": [{"normal_n": [9.8, 6.2], "downward_n": [-1.3, -1.1]}]}
        plan = [policy.act(obs) for _ in range(18)]
        for seed, expected in ((224, "load_miss"), (225, "success")):
            row = run("bayonet", seed, 3, interface="servo", actions=plan)
            self.assertEqual(row["reason"], expected)
            load = row["lock"]["load"]
            self.assertGreater(min(load["vertical_n"]), 0.05)
            self.assertAlmostEqual(
                sum(load["vertical_n"]), 1.8585 if expected == "success" else 1.3545, delta=0.01
            )
