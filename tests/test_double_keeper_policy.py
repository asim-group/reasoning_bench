"""Audit the tactile decisions and the open-loop bypass on the two covered lips."""

import unittest
from contextlib import closing
from unittest.mock import patch

from lab.core import Trial
from lab.double_keeper import build
from lab.keeper import PadMonitor

from examples.double_keeper import (
    BlindRegrip,
    BlindRim,
    BlindSweep,
    DeepShallow,
    FixedDeep,
    FixedShallow,
    NormalOnly,
    Policy,
    RepeatFirst,
    Reversed,
    ShallowDeep,
)


def execute(seed, actor, dt=0.002, mode="report", field="opposition_y_n"):
    """Supply one force channel only. Run all commands even after an early seat."""
    history, commands = [], []
    with closing(Trial(build(seed, 1), dt=dt)) as t:
        t.pads = t.pad_monitor = PadMonitor(t, mode)
        with patch.object(t.arm, "solve", side_effect=AssertionError("online IK")):
            while not t.error and t.used < t.budget:
                action = actor.act({"pad_history": history} if field else {})
                if action == "stop":
                    break
                commands.append(action)
                t.act(action)
                if field:
                    history.append({field: t.pads.history[-1][field].copy()})
                if t.pad_monitor.interruption:
                    raise AssertionError("Unexpected guard intervention")

        def seated():
            return t.success() and t.arm.tip(t.data)[2] >= 0.08

        held = seated()
        if held:
            for _ in range(round(0.25 / dt)):
                t._step()
                held &= seated()
        if t.external or t.data.warning.number.any():
            raise AssertionError("Invalid trial")
        return held, history, commands


class DoubleKeeperPolicyTests(unittest.TestCase):
    def test_force_only_choices_and_independent_lips(self):
        results = []
        actor = Policy()
        for seed, first, second in (
            (160, False, False),
            (161, False, True),
            (162, True, False),
            (163, True, True),
        ):
            actor.reset()
            success, history, commands = execute(seed, actor)
            self.assertTrue(success)
            self.assertEqual(actor.decisions, [first, second])
            self.assertEqual(len(commands), 8 + 3 * first + 2 * second)
            results.append((history, commands))

        for history, commands in results:
            self.assertEqual(history[:3], results[0][0][:3])
            self.assertEqual(commands[:4], results[0][1][:4])
        self.assertNotEqual(results[0][0][3], results[2][0][3])
        for a, b, step in ((0, 1, 6), (2, 3, 9)):
            self.assertEqual(results[a][0][: step - 1], results[b][0][: step - 1])
            self.assertEqual(results[a][1][:step], results[b][1][:step])
            self.assertNotEqual(results[a][0][step - 1], results[b][0][step - 1])

    def test_shifted_depths_and_half_step_with_guard(self):
        for seed in range(164, 168):
            with self.subTest(seed=seed):
                self.assertTrue(execute(seed, Policy(), 0.001, "guard")[0])

    def test_fixed_branches_and_ablation(self):
        self.assertFalse(execute(161, RepeatFirst())[0])
        self.assertFalse(execute(162, Reversed())[0])
        self.assertTrue(execute(163, NormalOnly(), field="normal_n")[0])
        for actor_type, expected in (
            (FixedShallow, [False, False]),
            (ShallowDeep, [False, True]),
            (DeepShallow, [True, False]),
            (FixedDeep, [True, True]),
        ):
            actor = actor_type()
            for _ in range(8 + 3 * expected[0] + 2 * expected[1]):
                self.assertEqual(len(actor.act({})), 9)
            self.assertEqual(actor.act({}), "stop")
            self.assertEqual(actor.decisions, expected)

    def test_missing_sensor_fails_at_first_decision(self):
        actor = Policy()
        for _ in range(4):
            actor.act({})
        with self.assertRaisesRegex(ValueError, "pad-monitor"):
            actor.act({"pad_history": [{"normal_n": [2, 2]}]})

    def test_single_blind_sequence_for_opposite_depths(self):
        actor = BlindSweep()
        for seed in (161, 162):
            actor.reset()
            success, _, actions = execute(seed, actor, mode="guard", field=None)
            self.assertTrue(success)
            self.assertEqual(actions, [list(c) for c in BlindSweep.path])
            self.assertEqual(len(actions), 17)

    def test_bar_stops_the_first_sweep_but_allows_a_blind_regrip(self):
        for seed in (169, 170):
            with self.subTest(seed=seed):
                self.assertFalse(execute(seed, BlindSweep(), field=None)[0])
                success, _, actions = execute(seed, BlindRegrip(), mode="guard", field=None)
                self.assertTrue(success)
                self.assertEqual(actions, [list(c) for c in BlindRegrip.path])
                self.assertEqual(len(actions), 20)

    def test_blind_rim_contact_can_seat_both_channel_orders(self):
        for seed in (177, 178):
            with self.subTest(seed=seed):
                success, _, actions = execute(seed, BlindRim(), mode="guard", field=None)
                self.assertTrue(success)
                self.assertEqual(actions, [list(c) for c in BlindRim.path])
                self.assertEqual(len(actions), 17)
