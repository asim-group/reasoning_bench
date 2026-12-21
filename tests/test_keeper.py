"""Public contact sensing on the covered spring latch and controls on the same rig."""

import os
import unittest
from contextlib import closing
from unittest.mock import patch

import numpy as np
from lab import keeper
from lab.cameras import snapshot
from lab.core import Trial
from lab.experiment import decision_request, joint_library, picture, sense
from lab.pads import PadFeedback

from examples.keeper import FixedDeep, FixedMiddle, FixedShallow, Overpress, Policy, Reversed
from tools.check_keeper import measure, pad_input


def run_actor(t, actor):
    """Withhold even proprioception and reject any online IK call after reset."""
    t.pads = PadFeedback(t.model, t.dt)
    history = []
    before = None
    with patch.object(t.arm, "solve", side_effect=AssertionError("online IK")):
        while t.used < t.budget and not t.error:
            if t.used == 3:
                before = (
                    decision_request(t, history, "servo", None, camera_only=True),
                    snapshot(t),
                )
            action = actor.act({"pad_history": t.pads.history})
            if action == "stop":
                break
            t.act(action)
            history.append({"action": action, "after": sense(t)})
    return before


class KeeperTests(unittest.TestCase):
    def test_reserved_range_and_privileged_witness(self):
        for seed, level in ((127, 1), (134, 1), (128, 2), (128, 3)):
            self.assertFalse(keeper.covered(seed, level))
            with self.assertRaises(ValueError):
                keeper.build(seed, level)
        for seed in range(128, 134):
            with closing(Trial(keeper.build(seed, 1))) as t:
                self.assertEqual(t.initial, {})
                self.assertEqual(t.budget, 12)
                hidden = np.flatnonzero(t.model.geom_group == 5)
                self.assertEqual(len(hidden), 8)
                self.assertTrue(np.all(t.model.geom_contype[hidden] != 0))
                self.assertEqual(set(joint_library(t)), {"approach"})
                for cmd in joint_library(t, privileged=True)["seat"]:
                    t.act(cmd)
                self.assertTrue(t.success())
                self.assertGreater(t.arm.tip(t.data)[2], 0.08)

    def test_first_push_is_the_first_evidence(self):
        before = None
        probes = {}
        for seed, choice in zip((128, 129, 130), (1, 2, 0), strict=True):
            with closing(Trial(keeper.build(seed, 1))) as t:
                actor = Policy()
                initial = run_actor(t, actor)
                if before is not None:
                    self.assertEqual(before, initial)
                before = initial
                self.assertTrue(t.success())
                self.assertFalse(t.external)
                self.assertGreater(t.arm.tip(t.data)[2], 0.08)
                self.assertEqual(actor.choice, choice)
                self.assertEqual(t.used, 6 + choice * 3)
                probes[seed] = t.pads.history
                actor.reset()
                self.assertIsNone(actor.choice)
                self.assertEqual(actor.step, 0)
        self.assertNotEqual(probes[128][3], probes[130][3])
        self.assertEqual(probes[128][:6], probes[129][:6])
        self.assertNotEqual(probes[128][6], probes[129][6])

    def test_shifted_depths_at_half_step(self):
        for seed in range(131, 134):
            with closing(Trial(keeper.build(seed, 1), dt=0.001)) as t:
                run_actor(t, Policy())
                self.assertTrue(t.success())

    def test_fixed_wrong_depth_and_overload(self):
        for actor, seed in (
            (FixedShallow, 128),
            (FixedMiddle, 129),
            (FixedDeep, 130),
            (Reversed, 128),
            (Overpress, 130),
        ):
            with self.subTest(actor=actor.__name__), closing(Trial(keeper.build(seed, 1))) as t:
                run_actor(t, actor())
                self.assertFalse(t.success())
                if actor is Overpress:
                    self.assertEqual(t.error, "overload")

    def test_post_push_bias_is_shared_and_replayed(self):
        samples = [{"normal_n": [2.0, 3.0], "downward_n": [0.1, 0.3]}] * 8
        feedback = pad_input(samples, 0.6)
        self.assertEqual(set(feedback), {"pad_history"})
        for i, reading in enumerate(feedback["pad_history"], start=1):
            expected = [2.3, 3.3] if i in (4, 7) else [2.0, 3.0]
            self.assertEqual(reading, {"normal_n": expected})
        self.assertEqual(samples[3]["normal_n"], [2.0, 3.0])

        matched = measure((130, 0.002, Policy, 0.0))
        biased = measure((130, 0.002, Policy, 1.1))
        self.assertTrue(matched["success"])
        self.assertFalse(biased["success"])
        self.assertEqual(matched["measured_delta_n"][0], biased["measured_delta_n"][0])
        self.assertNotEqual(matched["actions_sha256"], biased["actions_sha256"])

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_identical_reset_views(self):
        views = []
        for seed in range(128, 134):
            with closing(Trial(keeper.build(seed, 1))) as t:
                views.append(picture(t))
        self.assertEqual(len(set(views)), 1)
