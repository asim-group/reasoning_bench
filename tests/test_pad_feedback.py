"""Fingertip readings must come from the physical interaction and survive replay."""

import json
import unittest
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from lab import agents
from lab.catalog import build
from lab.cli import _verify
from lab.core import Trial
from lab.experiment import joint_library, run
from lab.pads import PadFeedback


class PadTests(unittest.TestCase):
    def test_only_named_pads_and_rolling_mean(self):
        with closing(Trial(build("friction-lift", 11, 3))) as t:
            p = PadFeedback(t.model, t.dt)
            left, right = (t.model.geom("pad_" + side).id for side in ("left", "right"))
            contact = SimpleNamespace(geom=(left, 0), frame=np.eye(3))
            force = np.array([3, 0, 2, 0, 0, 0])
            p.begin_command()
            p.begin_step()
            p.contact(contact, force)
            for _ in range(50):
                p.begin_step()
                contact.geom = (0, right)
                p.contact(contact, force)
                contact.geom = (1, 2)
                p.contact(contact, force)
            p.finish_command()
            self.assertEqual(p.history[0]["normal_n"], [0, 3])
            self.assertEqual(p.history[0]["downward_n"], [0, -2])
            self.assertEqual(p.history[0]["normal_impulse_ns"], [0.006, 0.3])
            p.begin_command()
            p.begin_step()
            p.finish_command()
            self.assertTrue(all(v == [0, 0] for v in p.history[1].values()))

    def test_measured_load_matches_airborne_weight_at_two_steps(self):
        with closing(Trial(build("friction-lift", 11, 3))) as t:
            lib = joint_library(t)
            weights = [float(t.model.body(f"case{i}").mass[0] * 9.81) for i in range(3)]
        for dt in (0.002, 0.001):
            for i, weight in enumerate(weights):
                r = run(
                    "friction-lift",
                    11,
                    3,
                    interface="servo",
                    actions=lib[f"collect_{i}"],
                    model="replay",
                    rgb=False,
                    dt=dt,
                )
                self.assertGreater(r["final"]["measurements"][f"case{i}"][2], 190)
                self.assertEqual(len(r["pad_history"]), 5)
                self.assertEqual(r["pad_history"][0]["normal_n"], [0, 0])
                self.assertAlmostEqual(sum(r["pad_history"][-1]["downward_n"]), weight, delta=0.01)
                self.assertGreater(min(r["pad_history"][-1]["normal_n"]), 10)

    def test_unassisted_input_includes_past_contacts_and_replay_detects_tampering(self):
        with closing(Trial(build("friction-lift", 11, 3))) as t:
            actions = joint_library(t)["collect_2"]
        replies = [({"joints": batch, "skills": []}, "test") for batch in (actions, [])]
        with patch.object(agents, "ask", side_effect=replies) as ask:
            row = run("friction-lift", 11, 3, interface="servo", model="test/stub", rgb=False)
        first, second = [json.loads(c.args[2]) for c in ask.call_args_list]
        vector = ask.call_args.args[3]["properties"]["joints"]["items"]
        self.assertEqual((vector["minItems"], vector["maxItems"]), (9, 9))
        self.assertEqual(first["pad_history"], [])
        self.assertEqual(second["pad_history"], row["pad_history"])
        self.assertNotIn("waypoint_library", second)
        self.assertNotIn("mass", json.dumps(second["pad_history"]))
        _verify("lift", row, None)
        row["pad_history"][-1]["downward_n"][0] = 100
        with self.assertRaisesRegex(ValueError, "pad_history"):
            _verify("lift", row, None)
