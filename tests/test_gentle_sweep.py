"""A fixed joint sequence can satisfy the precision latch's 15 N diagnostic."""

import unittest
from contextlib import closing
from unittest.mock import patch

from lab.core import Trial
from lab.keeper import PadMonitor
from lab.precision_keeper import build

from examples.gentle_sweep import GentleSweep


class GentleSweepTests(unittest.TestCase):
    def test_commands_need_no_observation(self):
        actor = GentleSweep()
        for obs in (None, {"pad_history": [{"opposition_y_n": [99, 99]}]}):
            actor.reset()
            commands = [actor.act(obs) for _ in range(20)]
            self.assertEqual(commands, [list(row) for row in GentleSweep.path])
            self.assertTrue(all(len(command) == 9 for command in commands))
            self.assertEqual(actor.act(obs), "stop")

    def test_full_path_under_15_n_at_both_timesteps(self):
        # The evaluator can finish on the penultimate command. Execute every
        # row here so that an earlier seat cannot conceal a later impact.
        for seed, dt in ((192, 0.002), (198, 0.002), (201, 0.001), (207, 0.001)):
            with self.subTest(seed=seed, dt=dt), closing(Trial(build(seed, 1), dt=dt)) as t:
                actor = GentleSweep()
                t.pads = t.pad_monitor = PadMonitor(t, "guard")
                with patch.object(t.arm, "solve", side_effect=AssertionError("online IK")):
                    for command in GentleSweep.path:
                        action = actor.act(None)
                        self.assertEqual(action, list(command))
                        t.act(action)
                        self.assertFalse(t.error)
                        self.assertIsNone(t.pad_monitor.interruption)
                self.assertEqual(t.used, 20)
                for _ in range(round(0.25 / dt)):
                    t._step()
                    self.assertTrue(t.success())
                    self.assertGreaterEqual(t.arm.tip(t.data)[2], 0.08)
                self.assertFalse(t.external)
                self.assertFalse(t.data.warning.number.any())
                self.assertLessEqual(t.peak_force, 15.0)
