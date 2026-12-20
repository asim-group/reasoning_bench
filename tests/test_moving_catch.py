"""Verify passive timing, observation boundaries, failure cases and replay."""

import json
import os
import unittest
from contextlib import closing

import numpy as np
from lab.catalog import build
from lab.cli import _default_seeds, _summary, _verify
from lab.core import Trial
from lab.experiment import decision_request, joint_library, run, sense
from lab.moving_catch import Ride, damping
from lab.pads import PadFeedback

from tools.check_moving_catch import cases, replay

TASK = "moving-catch"


def fast_drop():
    design = build(TASK, 20, 3)
    path = design.skills["lift"][:-1] + [
        (0, -65, 122, 34, 100),
        (-40, -65, 122, 34, 100),
        (-40, -65, 122, 68, 100),
        (-40, -65, 195, 68, 450),
    ]
    design.skills["quick"] = path
    with closing(Trial(design)) as t:
        return joint_library(t)["quick"]


class MovingCatchTests(unittest.TestCase):
    def test_intermediate_drag_is_paired_without_a_prompt_cue(self):
        for seed in range(64, 128, 2):
            low, high = sorted([damping(seed), damping(seed + 1)])
            self.assertGreaterEqual(low, 6.6)
            self.assertLessEqual(high, 16)
            self.assertGreater(high / low, 1.52)
            self.assertEqual(build(TASK, seed, 3).prompt, build(TASK, seed + 1, 3).prompt)

    def test_spring_stays_latched_and_first_lift_is_uninformative(self):
        requests, positions = [], []
        self.assertEqual(_default_seeds(TASK), [48, 49])
        for seed in (48, 49):
            with closing(Trial(build(TASK, seed, 3))) as t:
                t.pads = PadFeedback(t.model, t.dt)
                t.on_step = Ride(t, 3, None)
                t.budget = 15
                history = []
                t._settle(0.5)
                self.assertLess(t.data.joint("travel").qpos[0], 0.00001)
                self.assertGreater(t.data.joint("travel").qfrc_passive[0], 0.35)
                path = joint_library(t)["lift"]
                for cmd in path:
                    t.act(cmd)
                    history.append({"action": cmd, "after": sense(t)})
                self.assertFalse(t.error)
                self.assertEqual(t.data.joint("second_dashpot").qpos[0], 0)
                observations = [
                    decision_request(t, history, mode, None, camera_only=True)
                    for mode in ("servo", "joints")
                ]
                servo, joints = (json.loads(item[1]) for item in observations)
                self.assertNotIn("waypoint_library", servo)
                self.assertNotIn("intercept", joints["waypoint_library"])
                self.assertNotIn("measurements", servo["history"][-1]["after"])
                requests.append(observations)
                t.act([*cmd[:-1], 600])
                positions.append(t.observe()["cup_x_mm"])
                self.assertGreater(t.data.joint("second_dashpot").qpos[0], 0)
                self.assertFalse(t.external)
        self.assertEqual(requests[0], requests[1])
        self.assertGreater(abs(positions[1] - positions[0]), 16)

    def test_same_fast_drop_lands_on_the_guard(self):
        actions = fast_drop()
        for seed in (20, 21):
            self.assertEqual(damping(seed), damping(seed + 24))
            self.assertTrue(run(TASK, seed, 3, actions=actions)["success"])
            guarded = run(TASK, seed + 24, 3, actions=actions)
            self.assertFalse(guarded["success"])
            self.assertIsNone(guarded["ride"]["entry"])
            self.assertEqual(
                guarded["support_loads"]["vertical_contacts_n"][0]["support"], "loading_guard"
            )

    def test_catch_ride_and_replay(self):
        rows = [run(TASK, seed, 3) for seed in (48, 49)]
        self.assertEqual(_summary(rows)["pairs_solved"], 1)
        for row in rows:
            ride = row["ride"]
            self.assertGreaterEqual(ride["entry"]["cup_x_mm"], 20)
            self.assertGreater(ride["entry"]["margin_mm"], 5)
            self.assertLessEqual(ride["landing"]["cup_x_mm"], 114)
            self.assertGreater(ride["peak_deck_n"], 20)
            self.assertLess(row["physics"]["penetration_mm"], 1.5)
            self.assertAlmostEqual(row["support_loads"]["weight_n"], 0.216 * 9.81)
            self.assertLess(row["support_loads"]["max_relative_residual"], 0.02)
            self.assertGreater(
                row["final"]["measurements"]["cup_x_mm"] - ride["cup_after_command_mm"][-1], 2.45
            )
        actions = [step["action"] for step in rows[0]["trajectory"]]
        self.assertTrue(run(TASK, 48, 3, actions=actions, dt=0.001)["success"])
        self.assertEqual(run(TASK, 49, 3, actions=actions)["reason"], "missed_cup")
        self.assertFalse(run(TASK, 48, 3, actions=actions[:-1])["success"])
        wait = [*actions[4][:-1], 5000]
        self.assertEqual(run(TASK, 48, 3, actions=actions[:5] + [wait])["reason"], "late_catch")
        rows[0]["ride"]["entry"] = None
        with self.assertRaisesRegex(ValueError, "ride"):
            _verify("tampered", rows[0], None)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_swapping_only_the_new_frame_changes_the_drop(self):
        rows = list(cases(48, 1, "mujoco"))
        matched, wrong = rows[0], rows[2]
        np.testing.assert_array_equal(matched[2][:6], wrong[2][:6])
        self.assertEqual(matched[3]["lifted_sha256"], wrong[3]["lifted_sha256"])
        self.assertNotEqual(matched[3]["post_hold_sha256"], wrong[3]["post_hold_sha256"])
        self.assertEqual(replay(matched)["outcome"], "success")
        self.assertEqual(replay(wrong)["outcome"], "missed_cup")

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_intermediate_rate_defeats_the_two_target_control(self):
        matched = next(
            case
            for case in cases(64, 1, "mujoco")
            if case[0] == 65 and case[3]["mode"] == "matched"
        )
        shortcut = next(case for case in cases(64, 1, "mujoco", bins=True) if case[0] == 65)
        self.assertEqual(matched[3]["post_hold_sha256"], shortcut[3]["post_hold_sha256"])
        self.assertEqual(replay(matched)["outcome"], "success")
        self.assertEqual(replay(shortcut)["outcome"], "missed_cup")
