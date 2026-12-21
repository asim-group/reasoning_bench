"""Probe causality and contact-only transfer on the precision Spring Latch."""

import unittest
from contextlib import closing
from itertools import product
from unittest.mock import patch

from lab.core import Trial
from lab.keeper import PadMonitor
from lab.precision_keeper import build

from examples.precision_keeper import Fixed, NormalOnly, Policy, RepeatFirst, Reversed
from examples.precision_sweep import BlindSweep


def execute(seed, actor, dt=0.002, field="opposition_y_n"):
    """Supply one pair of measured forces per action, with no simulator handles."""
    commands, readings = [], []
    with closing(Trial(build(seed, 1), dt=dt)) as t:
        t.pads = t.pad_monitor = PadMonitor(t, "guard")
        with patch.object(t.arm, "solve", side_effect=AssertionError("online IK")):
            while not t.error and t.used < t.budget:
                action = actor.act({"pad_history": readings} if field else {})
                if action == "stop":
                    break
                commands.append(action)
                t.act(action)
                if t.pad_monitor.interruption:
                    raise AssertionError("Unexpected guard intervention")
                if field:
                    readings.append({field: t.pads.history[-1][field].copy()})

        def seated():
            return t.success() and t.arm.tip(t.data)[2] >= 0.08

        held = seated()
        if held:
            for _ in range(round(0.25 / dt)):
                t._step()
                held &= seated()
        if t.external or t.data.warning.number.any():
            raise AssertionError("Invalid trial")
        return held, commands, readings


class PrecisionPolicyTests(unittest.TestCase):
    def test_decisions_follow_independent_probes(self):
        actor = Policy()
        trials = {}
        for seed in range(192, 201):
            with self.subTest(seed=seed):
                first, second = divmod(seed - 192, 3)
                actor.reset()
                passed, commands, readings = execute(seed, actor)
                self.assertTrue(passed)
                self.assertEqual(actor.decisions, [first, second])
                self.assertEqual(len(commands), (6, 10, 12)[first] + (2, 5, 7)[second])
                self.assertEqual(len(actor.probe_steps), 2 + int(first > 0) + int(second > 0))
                trials[first, second] = commands, readings

        def compare(a, b, step):
            ca, ra = trials[a]
            cb, rb = trials[b]
            self.assertEqual(ca[:step], cb[:step])
            self.assertEqual(ra[: step - 1], rb[: step - 1])
            self.assertNotEqual(ra[step - 1], rb[step - 1])
            self.assertNotEqual(ca[step], cb[step])

        for channel in range(3):
            compare((0, channel), (1, channel), 4)
            compare((1, channel), (2, channel), 7)
            probe = (6, 10, 12)[channel]
            compare((channel, 0), (channel, 1), probe)
            compare((channel, 1), (channel, 2), probe + 3)

    def test_reordered_depths_at_half_step(self):
        decisions = []
        for seed in range(201, 210):
            with self.subTest(seed=seed):
                actor = Policy()
                self.assertTrue(execute(seed, actor, dt=0.001)[0])
                decisions.append(tuple(actor.decisions))
        self.assertCountEqual(decisions, product(range(3), repeat=2))

    def test_controls_with_restricted_inputs(self):
        self.assertTrue(execute(200, NormalOnly(), field="normal_n")[0])
        self.assertFalse(execute(193, RepeatFirst())[0])
        self.assertFalse(execute(200, Reversed())[0])
        self.assertTrue(execute(194, Fixed(0, 2), field=None)[0])
        self.assertFalse(execute(193, Fixed(0, 2), field=None)[0])

    def test_supports_a_single_current_reading(self):
        actor = Policy()
        for _ in range(4):
            actor.act({})
        with self.assertRaisesRegex(ValueError, "pad-monitor"):
            actor.act({"pad_history": [{"normal_n": [2, 2]}]})
        self.assertEqual(actor.step, 4)
        actor.act({"pad_history": [{"opposition_y_n": [1.5, 1.5]}]})
        self.assertEqual(actor.attempt, 1)
        self.assertEqual(actor.decisions, [])
        self.assertEqual(actor.probe_steps, [4])

    def test_blind_sweep_uses_the_same_twenty_commands(self):
        actor = BlindSweep()
        for seed in (194, 196, 198):
            with self.subTest(seed=seed):
                actor.reset()
                passed, commands, readings = execute(seed, actor, field=None)
                self.assertTrue(passed)
                self.assertFalse(readings)
                self.assertEqual(len(commands), 20)
                self.assertEqual(commands, [list(c) for c in BlindSweep.path])
                self.assertEqual(actor.act({}), "stop")
