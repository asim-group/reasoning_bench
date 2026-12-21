"""Travel before contact, reversal and controlled release on the slotted drive."""

import unittest
from contextlib import closing

from lab.cli import _summary
from lab.core import Trial
from lab.experiment import run
from lab.reversing_rail import Journey, build, layout

from examples.reversing_rail import Gentle, Slotted
from tests.test_reversing_rail import camera


def path(seed):
    policy = Slotted()
    output = []
    for i in range(8):
        offset = (7 if seed == 33 else -7) if i >= 4 else 0
        cmd = policy.act({"prompt": build(seed, 3).prompt, "rgb_side": camera(offset)})
        if cmd == "stop":
            return output
        output.append(cmd)
    raise AssertionError("Unexpected slotted motion length")


class SlotTests(unittest.TestCase):
    def test_free_travel_and_engagement(self):
        for seed in range(32, 64):
            self.assertEqual(layout(seed), layout(seed - 32))
        for seed in (32, 33):
            with closing(Trial(build(seed, 3))) as t:
                t.on_step = Journey(t, 3, None)
                self.assertEqual(t.model.neq, 1)
                self.assertEqual(t.model.ntendon, 1)
                for command in Gentle().commands:
                    t.act(command)
                self.assertGreater(t.data.qpos[2], 0.001)
                self.assertAlmostEqual(t.data.qpos[0], 0, places=8)
                self.assertAlmostEqual(t.data.qvel[1], 0, places=8)
                t.act(path(seed)[3])
                self.assertGreater(t.data.qpos[0] * layout(seed)[1], 0.005)
                self.assertLess(t.on_step.deflection, 0.001)

    def test_matching_finishes_and_dwell_at_both_timesteps(self):
        for dt in (0.002, 0.001):
            outcomes = []
            for seed in (32, 33):
                action = path(seed)
                row = run("reversing-rail", seed, 3, interface="servo", actions=action, dt=dt)
                self.assertEqual(row["reason"], "success")
                self.assertLess(abs(row["journey"]["driver_mm_s"]), 5)
                self.assertLess(row["journey"]["peak_link_error_mm"], 1)
                outcomes.append(row)
            self.assertEqual(_summary(outcomes)["slot_mm"], 8)
            with self.assertRaisesRegex(ValueError, "slotted"):
                _summary([outcomes[0], dict(outcomes[1], seed=1)])
            forward = path(33)
            del forward[4]
            failed = run("reversing-rail", 33, 3, interface="servo", actions=forward, dt=dt)
            self.assertEqual(failed["reason"], "missed_delivery")
