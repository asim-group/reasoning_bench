"""Verify passive timing, observation boundaries, failure cases and replay."""

import json
import os
import unittest
from contextlib import closing
from unittest.mock import patch

import numpy as np
from lab.cameras import snapshot
from lab.catalog import build
from lab.cli import _default_seeds, _summary, _verify
from lab.core import Trial
from lab.experiment import decision_request, joint_library, run, sense
from lab.moving_catch import BURST, CHUTE, Ride, damping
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
    def test_callback_cannot_silently_run_reference(self):
        with self.assertRaisesRegex(ValueError, "custom model label"):
            run(TASK, BURST, 3, policy=object(), interface="joints")

    def test_burst_captures_inside_a_batch_and_cannot_be_retimed(self):
        ref = run(TASK, BURST, 3)
        self.assertTrue(ref["success"])
        commands = [s["action"] for s in ref["trajectory"]]
        # A shorter hold of 400 ms samples just before the second exposure.
        commands[5][-1] = 400
        batches = iter((commands[:6], commands[6:7], []))
        observations = []

        def actor(model, role, prompt, schema, images, **kwargs):
            observations.append((role, images))
            return {"skills": [], "joints": next(batches)}, model

        def capture(t, view):
            return f"{t.ticks}-{view}".encode()

        with (
            patch("lab.experiment.agents.ask", side_effect=actor),
            patch("lab.experiment.picture", side_effect=capture),
        ):
            result = run(TASK, BURST, 3, model="test", interface="servo", camera_only=True)
        first, second = result["calls"][1:]
        self.assertEqual(first["exposure_clock"], {"elapsed_ms": 1940, "captured_ms": [1240]})
        self.assertEqual(first["frozen_step"], 5)
        self.assertEqual(second["exposure_clock"]["captured_ms"], [1240, 2140])
        self.assertIn("2140", observations[-1][0])
        self.assertEqual(observations[-1][1][-2:], observations[1][1][1:3])
        tick = lambda i: int(observations[i][1][0].split(b"-")[0])
        self.assertEqual(tick(2) - tick(1), 1800)

    def test_timed_chute_clock_and_direct_actor_boundary(self):
        with self.assertRaisesRegex(ValueError, "camera-only"):
            run(TASK, CHUTE, 3, model="test", interface="servo")
        # Feed one joint vector per decision, including new decisions once
        # the camera has stopped, to test the request actually sent to agents.
        commands = [s["action"] for s in run(TASK, CHUTE, 3)["trajectory"]]
        requests = []

        def actor(model, role, prompt, schema, images, **kwargs):
            self.assertNotIn("measurements", prompt)
            self.assertNotIn("waypoint_library", prompt)
            requests.append((role, json.loads(prompt), images))
            return {"skills": [], "joints": [commands[len(requests) - 1]]}, model

        def capture(t, view):
            self.assertFalse(t.on_step.shutter_closed)
            return f"{t.used}-{view}".encode()

        with (
            patch("lab.experiment.agents.ask", side_effect=actor),
            patch("lab.experiment.picture", side_effect=capture),
        ):
            row = run(TASK, CHUTE, 3, model="test", interface="servo", camera_only=True, calls=15)
        self.assertTrue(row["success"])
        self.assertEqual(len(requests), 9)
        self.assertEqual(requests[6][2][-2:], [b"5-side", b"5-detail"])
        for i in (7, 8):
            self.assertEqual(row["calls"][i]["frozen_step"], 6)
            self.assertEqual(requests[i][2], requests[6][2])
            self.assertIn("Cameras are frozen", requests[i][0])
            self.assertNotEqual(requests[i][1]["observation"], requests[6][1]["observation"])
        self.assertLess(row["ride"]["entry"]["margin_mm"], 4)
        self.assertFalse(run(TASK, CHUTE + 1, 3, actions=commands)["success"])

    def test_chute_rejects_an_off_center_drop(self):
        with closing(Trial(build(TASK, CHUTE, 3))) as t:
            lift = joint_library(t)["lift"]
            transfer, release, withdraw = joint_library(t)["drop80"]
            commands = [*lift, [*lift[-1][:-1], 600], transfer, release, withdraw]
        row = run(TASK, CHUTE, 3, actions=commands)
        self.assertEqual(row["reason"], "chute_contact")
        self.assertIsNone(row["ride"]["entry"])

    def test_intermediate_drag_is_paired_without_a_prompt_cue(self):
        for seed in range(64, 128, 2):
            low, high = sorted([damping(seed), damping(seed + 1)])
            if 100 <= seed <= 111:
                # Both drag stages change in the timed comparisons.
                self.assertGreaterEqual(low, 7.8)
                self.assertLessEqual(high, 19.5)
                self.assertTrue(build(TASK, seed, 3).remember_inspection)
            else:
                self.assertGreaterEqual(low, 6.6)
                self.assertLessEqual(high, 16)
                self.assertFalse(build(TASK, seed, 3).remember_inspection)
            self.assertGreater(high / low, 1.52)
            self.assertEqual(build(TASK, seed, 3).prompt, build(TASK, seed + 1, 3).prompt)

    def test_spring_stays_latched_and_first_lift_is_uninformative(self):
        requests, positions = [], []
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

    def test_return_cables_and_history_ambiguity(self):
        self.assertEqual(_default_seeds(TASK), [100, 101])
        states = {}
        for seed in (100, 101, 102, 103):
            with closing(Trial(build(TASK, seed, 3))) as t:
                m, d = t.model, t.data
                self.assertEqual(m.ntendon, 2)
                self.assertEqual(m.joint("travel").stiffness[0], 0)
                t.budget = 15
                t.on_step = Ride(t, 3, None)
                lift = joint_library(t)["lift"]
                frames = []
                for i, action in enumerate([*lift, [*lift[-1][:-1], 600]]):
                    t.act(action)
                    self.assertFalse(t.error)
                    # Check the spring law independently of both drag terms.
                    force = (d.ten_length - m.tendon_lengthspring[:, 0]) * m.tendon_stiffness
                    x = d.body("carriage").xpos[0]
                    np.testing.assert_allclose(force, 0.425 * (0.366 - x), atol=1e-10)
                    self.assertEqual(d.joint("travel").qfrc_actuator[0], 0)
                    if i < 4:
                        continue
                    before = d.qpos.copy()
                    out = snapshot(t)
                    np.testing.assert_array_equal(before, d.qpos)
                    self.assertEqual(len(out["objects"]), len(out["frames"][0]))
                    for j, name in enumerate(("spring_front", "spring_rear")):
                        length = sum(
                            2 * o["size"][1] for o in out["objects"] if o["name"].startswith(name)
                        )
                        self.assertAlmostEqual(length, d.ten_length[j], delta=0.000051)
                    frames.append(out)
                states[seed] = (*frames, float(d.joint("travel").qvel[0]))
        for a, b in ((100, 102), (101, 103)):
            self.assertEqual(states[a][0], states[b][0])
            self.assertNotEqual(states[a][1], states[b][1])
        self.assertNotEqual(states[100][0], states[101][0])
        self.assertEqual(states[100][1], states[101][1])
        self.assertGreater(states[100][2] - states[101][2], 0.012)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_only_the_earlier_image_changes_the_intercept(self):
        trials = list(cases(100, 1, "mujoco"))
        matched, swapped = trials[0], trials[2]
        self.assertEqual(matched[3]["post_hold_sha256"], swapped[3]["post_hold_sha256"])
        self.assertNotEqual(matched[3]["lifted_sha256"], swapped[3]["lifted_sha256"])
        np.testing.assert_array_equal(matched[2][:6], swapped[2][:6])
        self.assertEqual(replay(matched)["outcome"], "success")
        self.assertEqual(replay(swapped)["outcome"], "missed_cup")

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
