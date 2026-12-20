"""Numerical feedback from the simulated slides and the level-track control."""

import unittest
from contextlib import closing

import numpy as np
from lab import catch_transfer as transfer
from lab.core import Trial
from lab.experiment import decision_request, joint_library, run
from lab.moving_catch import build
from lab.pads import PadFeedback

TASK = "moving-catch"


class RailTests(unittest.TestCase):
    def test_slide_forces_reference_and_prompt(self):
        requests = []
        for seed, source in enumerate(transfer.RESISTANCE_SOURCES, transfer.RESISTANCE_START):
            self.assertEqual(transfer.settings(seed), transfer.settings(source))
            paths = []
            for n in (source, seed):
                with closing(Trial(build(TASK, n, 3))) as t:
                    model = t.model
                    axes = [
                        model.joint(name).dofadr[0]
                        for name in ("travel", "dashpot", "second_dashpot")
                    ]
                    expected = (0, 0, 0) if n == source else (0.010, 0.002, 0.002)
                    np.testing.assert_array_equal(model.dof_frictionloss[axes], expected)
                    if n == seed:
                        t.pads = PadFeedback(model, t.dt)
                        requests.append(decision_request(t, [], "servo", None, camera_only=True))
                        self.assertIn("10 mN of dry", t.design.prompt)
                    else:
                        self.assertNotIn("10 mN of dry", t.design.prompt)
                    paths.append(joint_library(t, privileged=True)["intercept"])
            old, new = paths
            self.assertLess(old[1][-1], new[1][-1])
            self.assertLessEqual(new[1][-1], 5000)
            old[1][-1] = new[1][-1]
            self.assertEqual(old, new)
        self.assertTrue(all(r == requests[0] for r in requests))

    def test_timing_alone_recovers_a_missed_drop(self):
        for seed, expected in [(241, 4950), (242, 1290)]:
            row = run(TASK, seed, 3, interface="joints", rgb=False)
            self.assertTrue(row["success"])
            self.assertGreater(row["ride"]["entry"]["margin_mm"], 3.7)
            actions = [s["action"].copy() for s in row["trajectory"]]
            self.assertEqual(actions[6][-1], expected)
            actions[6][-1] = transfer.reference_ms(*transfer.settings(seed))
            wrong = run(TASK, seed, 3, interface="joints", rgb=False, actions=actions)
            self.assertEqual(wrong["reason"], "missed_cup")
            self.assertFalse(wrong["physics"]["warnings"])
