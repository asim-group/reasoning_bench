import json
import unittest
from contextlib import closing
from unittest.mock import patch

import numpy as np
from lab.bayonet import build
from lab.bayonet_load import fixture, pad_friction, pattern
from lab.cli import _summary
from lab.core import Trial
from lab.experiment import decision_request, run

from examples.bayonet import Clearance, Gentle, Ledge, Sweep, load_sequence, move, sequence
from tools.transfer_bayonet import matched_seeds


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
        for seeds in ((32, 64), (64, 88), (88, 96), (96, 128), (128, 160), (160, 224), (224, 288)):
            with self.assertRaisesRegex(ValueError, "distinct Bayonet"):
                _summary([{"task": "bayonet", "seed": s} for s in seeds])

    def test_paired_friction_covers_each_ledge_and_spring_twice(self):
        for seed in range(160, 224, 2):
            source = 128 + (seed - 160) // 2
            self.assertEqual({pad_friction(seed), pad_friction(seed + 1)}, {0.7, 1.1})
            for member in (seed, seed + 1):
                self.assertEqual(fixture(source), fixture(member))
                self.assertEqual(pattern(source), pattern(member))
            self.assertEqual(build(seed, 3).world, build(source, 3).world)

    def test_hidden_friction_reaches_both_contacts_but_never_the_request(self):
        observations = []
        for seed in (160, 161):
            with closing(Trial(build(seed, 3))) as t:
                observations.append(decision_request(t, [], "servo", [], camera_only=True)[1])
                for command in sequence(0)[:3]:
                    t.act(command)
                seen = set()
                for c in t.data.contact:
                    names = {t.model.geom(i).name for i in c.geom}
                    if "handle" in names:
                        seen.update(names - {"handle"})
                        np.testing.assert_allclose(
                            c.friction, [pad_friction(seed)] * 2 + [0.002, 0.00001, 0.00001]
                        )
                self.assertEqual(seen, {"pad_left", "pad_right"})
        self.assertEqual(*observations)

    def test_gate_transfer_preserves_spring_and_grip(self):
        for seed in range(96, 352):
            batch = matched_seeds(seed)
            self.assertIn(seed, batch)
            self.assertEqual({pattern(s) for s in batch}, set(range(4)))
            self.assertEqual({fixture(s) for s in batch}, {fixture(seed)})
            self.assertEqual({pad_friction(s) for s in batch}, {pad_friction(seed)})
        with self.assertRaises(ValueError):
            matched_seeds(64)

    @patch("examples.bayonet.bearing", return_value=-68)
    def test_gate_probe_changes_clearance_path_only_on_resistance(self, _):
        def commands(policy, normal):
            obs = {"rgb": None, "pad_history": [{"normal_n": [normal] * 2, "downward_n": [-2, -2]}]}
            result = []
            for _ in range(21):
                command = policy.act(obs)
                if command == "stop":
                    return result
                result.append(command)
            self.fail("Exceeded the action budget")

        self.assertEqual(commands(Sweep(), 7), commands(Sweep(), 9))
        blocked = commands(Clearance(), 9)
        clear = commands(Clearance(), 7)
        self.assertEqual(clear[:5], blocked[:5])
        self.assertEqual(len(blocked), 18)
        self.assertEqual(len(clear), 12)
        self.assertEqual(blocked[6], move(4.3, -1.1, 24, 400))
        self.assertEqual(commands(Ledge(), 9)[6], move(4.8, -1.1, 24, 400))
        self.assertEqual(blocked[-2], move(5.5, -67.8, 56, 310))
