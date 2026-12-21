import json
import unittest
from contextlib import closing
from math import degrees, radians

import numpy as np
from lab.cameras import snapshot
from lab.cli import _summary, _verify
from lab.core import Trial
from lab.experiment import decision_request, run
from lab.flywheel import INERTIAS, build, condition, fixture

from examples.bayonet import move, sequence
from examples.flywheel import Lift, coast, marker


def play(seed, actions):
    return run("flywheel", seed, 3, actions=actions, interface="servo")


class FlywheelTests(unittest.TestCase):
    def test_paired_reset_and_input(self):
        def reset(seed):
            with closing(Trial(build(seed, 3))) as t:
                request = json.loads(decision_request(t, [], "servo", [], camera_only=True)[1])
                self.assertNotIn("measurements", request["observation"])
                self.assertEqual(request["available"], [])
                return request, snapshot(t)

        for seed in range(0, 24, 2):
            a, b = fixture(seed), fixture(seed + 1)
            self.assertEqual(a[0], b[0])
            self.assertEqual(set(INERTIAS), {a[1], b[1]})
        for seed in (0, 12):
            self.assertEqual(reset(seed), reset(seed + 1))
        with self.assertRaises(ValueError):
            condition(24)
        with self.assertRaisesRegex(ValueError, "servo"):
            run("flywheel", 0, 3, interface="joints")
        with self.assertRaisesRegex(ValueError, "obscured"):
            marker(np.zeros((512, 512, 3)))

    def test_viscous_coast_and_no_transient_credit(self):
        for seed in (0, 1, 12, 13):
            with closing(Trial(build(seed, 3))) as t:
                self.assertAlmostEqual(t.dt, 0.00025)
                tau = fixture(seed)[1] / t.model.dof_damping[0]
                t.data.qvel[0] = radians(64)
                t._settle(0.1)
                self.assertAlmostEqual(
                    degrees(t.data.qpos[0] + tau * t.data.qvel[0]), 64 * tau, delta=0.01
                )
                self.assertFalse(t.contacts)
                t.data.qpos[-2:] = 0.03
                t.data.qpos[0] = radians(92.4)
                t.data.qvel[0] = radians(1)
                self.assertFalse(t.design.grade(t.data))
                t.data.qvel[0] = 0
                self.assertTrue(t.design.grade(t.data))

    def test_drive_limits_and_second_attempt(self):
        grip = sequence(0)[:3]
        self.assertEqual(play(0, grip + [move(0, 55, 24, 950)])["reason"], "drive_limit")
        self.assertEqual(
            play(0, grip + [move(0, 0, 45, 210), move(0, 0, 24, 210)])["reason"], "recontact"
        )

    def test_late_valid_rest(self):
        # A speed cutoff of 0.02 degrees/s used to reject this approach
        # 0.021 degrees short of the near boundary.
        end = 38.1169921875
        row = play(
            1,
            [
                *sequence(0)[:3],
                move(0, 20, 24, 500),
                move(0, end, 48, 560),
                move(-50, end, 60, 460),
            ],
        )
        self.assertEqual(row["reason"], "success")
        self.assertGreater(row["coast"]["wait_ms"], 11000)
        self.assertGreater(row["final"]["measurements"]["turn_deg"], 87.5)

    def test_pair_requires_two_successes_and_auditable_coast(self):
        rows = []
        for seed in (12, 13):
            target, inertia = fixture(seed)
            actions = [
                *sequence(0)[:3],
                move(0, 9, 24, 100),
                *coast(target, inertia == INERTIAS[1], True),
            ]
            row = play(seed, actions)
            self.assertTrue(row["success"])
            self.assertTrue(row["coast"]["gripped"])
            self.assertLess(row["coast"]["max_drive_deg"], 50)
            self.assertAlmostEqual(row["coast"]["release"]["projected_rest_deg"], target, delta=2.5)
            rows.append(row)
        self.assertEqual(_summary(rows)["score"], 100)
        self.assertEqual(_summary(rows[:1])["score"], 0)
        with self.assertRaisesRegex(ValueError, "distinct Flywheel"):
            _summary([rows[0], dict(rows[1], seed=1)])
        rows[0]["coast"]["release"]["turn_deg"] = -1
        with self.assertRaisesRegex(ValueError, "coast"):
            _verify("flywheel-0012", rows[0], None)

    def test_blind_lift_shortcut(self):
        commands = Lift().commands
        for seed in (0, 1):
            self.assertTrue(play(seed, commands)["success"])
            self.assertEqual(play(seed + 12, commands)["reason"], "missed_index")
