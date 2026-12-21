import json
import unittest
from contextlib import closing

import numpy as np
from lab.bayonet import build
from lab.bayonet_load import fixture, pattern
from lab.cli import _summary
from lab.core import Trial
from lab.experiment import decision_request, run

from examples.bayonet import Gentle, load_sequence, sequence


def simulate(seed, commands):
    return run("bayonet", seed, 3, interface="servo", actions=commands)


class BayonetLoadTests(unittest.TestCase):
    def test_equal_preload_and_public_interface(self):
        requests = []
        for seed in (64, 65):
            with closing(Trial(build(seed, 3))) as t:
                body = t.model.body("plug")
                self.assertAlmostEqual(float(body.mass[0]), 0.15)
                self.assertAlmostEqual(t.model.jnt_stiffness[0] * t.model.qpos_spring[0], 2.259)
                spec = json.loads(decision_request(t, [], "servo", [], camera_only=True)[1])
                self.assertNotIn("measurements", spec["observation"])
                self.assertNotIn("waypoint_library", spec)
                requests.append(spec)
        self.assertEqual(*requests)

    def test_spring_response_changes_correct_slot(self):
        shallow = load_sequence(-29, True)
        deep = load_sequence(-29, False)
        for seed, good, bad in ((64, shallow, deep), (65, deep, shallow)):
            row = simulate(seed, good)
            self.assertTrue(row["success"], row["reason"])
            load = row["lock"]["load"]
            self.assertAlmostEqual(sum(load["vertical_n"]), 1.8585, places=3)
            self.assertEqual(load["other_normal_n"], 0)
            self.assertGreaterEqual(row["lock"]["longest_hold_ms"], 250)
            self.assertEqual(simulate(seed, bad)["reason"], "load_miss")

    def test_fragile_distinguishes_release_height(self):
        self.assertEqual(simulate(88, load_sequence(-29, False))["reason"], "seat_overload")
        policy = Gentle()
        policy.shallow = -29
        gentle = simulate(88, sequence(0)[:4] + policy.finish(False))
        self.assertTrue(gentle["success"])
        self.assertLess(gentle["lock"]["load"]["peak_5ms_n"], 6)

    def test_interlock_crosses_both_springs_and_gates(self):
        for start in range(96, 160, 8):
            self.assertEqual(
                {(pattern(s), fixture(s)[3]) for s in range(start, start + 8)},
                {(gate, k) for gate in range(4) for k in (126, 238)},
            )
        with closing(Trial(build(128, 3))) as t:
            ledge = t.model.geom("ledge0_0")
            self.assertAlmostEqual(ledge.size[2], 0.0004)
            self.assertEqual(t.budget, 20)
            gate = t.model.geom("gate0_0")
            self.assertEqual(gate.contype[0], 1)
            self.assertEqual(gate.conaffinity[0], 2)
            self.assertTrue(np.all(t.model.geom_size[gate.id] > 0))

    def test_distinct_profiles_must_score_separately(self):
        for seeds in ((32, 64), (64, 88), (88, 96), (96, 128)):
            with self.assertRaisesRegex(ValueError, "distinct Bayonet"):
                _summary([{"task": "bayonet", "seed": s} for s in seeds])
