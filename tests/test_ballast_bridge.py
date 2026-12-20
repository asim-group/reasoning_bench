"""Hidden load, direct control, real support forces and anti-shortcut checks."""

import json
import os
import unittest
from contextlib import closing
from unittest.mock import patch

import numpy as np
from lab import agents, cameras
from lab.catalog import build
from lab.cli import _summary
from lab.core import Trial
from lab.experiment import decision_request, joint_library, picture, run, sense
from lab.pads import PadFeedback

TASK = "ballast-bridge"


def commands(lib, *keys):
    return [v for k in keys for v in lib[k]]


class BallastTests(unittest.TestCase):
    def test_continuation_verifies_original_decisions_and_physics_before_a_new_call(self):
        with closing(Trial(build(TASK, 8, 3))) as t:
            action = joint_library(t)["lift_beam"][0]
        kwargs = {"interface": "servo", "model": "test/stub", "rgb": False}
        first = ({"joints": [action], "skills": []}, "stub")
        stop = ({"joints": [], "skills": []}, "stub")
        with patch.object(agents, "ask", side_effect=[first, stop]) as ask:
            original = run(TASK, 8, 3, calls=1, **kwargs)
            self.assertEqual(original["reason"], "call_limit")
            extended = run(TASK, 8, 3, calls=2, continue_from=original, **kwargs)
            self.assertEqual(extended["continued_after_actions"], 1)
            self.assertEqual(extended["reason"], "stop")
            self.assertEqual(extended["trajectory"], original["trajectory"])
            self.assertEqual(len(original["calls"]), 1)
            self.assertEqual(len(extended["calls"]), 2)
            self.assertEqual(json.loads(ask.call_args.args[2])["observation"]["remaining"], 29)
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                run(TASK, 9, 3, calls=2, continue_from=original, **kwargs)
            original["pad_history"][0]["moment_y_nm"] += 1
            with self.assertRaisesRegex(ValueError, "reproduce"):
                run(TASK, 8, 3, calls=2, continue_from=original, **kwargs)
            self.assertEqual(ask.call_count, 2)

    def test_matched_resets_and_hidden_inserts(self):
        for bad in (-1, True, 0.1):
            with self.assertRaises(ValueError):
                build(TASK, bad, 3)
        for level, start, count in ((1, 0, 2), (2, 2, 2), (3, 0, 2), (3, 8, 4), (3, 12, 4)):
            scenes = set()
            for seed in range(start, start + count):
                with closing(Trial(build(TASK, seed, level))) as t:
                    q = t.data.qpos.copy()
                    snapshot = cameras.snapshot(t)
                    self.assertFalse(
                        any(g["name"].startswith("sealed_") for g in snapshot["objects"])
                    )
                    np.testing.assert_array_equal(q, t.data.qpos)
                    scenes.add(t.scene_hash)
                    public = (snapshot, t.design.prompt, sense(t), joint_library(t))
                    if seed == start:
                        first = public
                    else:
                        self.assertEqual(public, first)
            self.assertEqual(len(scenes), count)

    def test_stationary_squeeze_does_not_identify_insert(self):
        # The same public lift once exposed micrometre differences before liftoff.
        for seed in range(8, 12):
            with closing(Trial(build(TASK, seed, 3))) as t:
                t.pads = PadFeedback(t.model, t.dt, moment_data=t.data)
                t.budget = 30
                history = []
                for action in joint_library(t)["lift_beam"][:4]:
                    t.act(action)
                    history.append({"action": action, "after": sense(t)})
                requests = [
                    decision_request(t, history, mode, None, camera_only=True)
                    for mode in ("servo", "joints")
                ]
                self.assertNotIn("waypoint_library", requests[0][1])
                self.assertNotIn("measurements", requests[0][1])
                self.assertIn("pad_history", requests[1][1])
                self.assertIn("moment_y_nm", json.loads(requests[0][1])["pad_history"][-1])
                public = (requests, cameras.snapshot(t)["frames"])
                if seed == 8:
                    first = public
                else:
                    self.assertEqual(public, first)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_actual_squeeze_cameras(self):
        for seed in (8, 9):
            with closing(Trial(build(TASK, seed, 3))) as t:
                for action in joint_library(t)["lift_beam"][:4]:
                    t.act(action)
                views = ["top", "side"]
                frames = [picture(t, v) for v in views]
                if os.environ.get("BENCH_CYCLES") == "1":
                    frames.extend(cameras.cycles(t, views))
                if seed == 8:
                    first = frames
                else:
                    self.assertTrue(frames == first)

    def test_mass_and_moment_select_opposite_load_paths(self):
        # These two beams have equal first moments and a negative X offset.
        # Their centers of mass straddle the same off-center pedestal.
        episodes = [run(TASK, i, 3) for i in (8, 9)]
        self.assertEqual(_summary(episodes)["score"], 100)
        self.assertEqual(_summary(episodes[:1])["score"], 0)
        for seed, row in zip((8, 9), episodes, strict=True):
            self.assertEqual(row["completion"], "withdraw-165mm")
            self.assertEqual(row["interface"], "joints")
            actions = [s["action"] for s in row["trajectory"]]
            fine = run(TASK, seed, 3, actions=actions, dt=0.001)
            for result in (row, fine):
                self.assertTrue(result["success"])
                self.assertLess(result["physics"]["penetration_mm"], 0.8)
                self.assertFalse(result["physics"]["external"])
                self.assertFalse(result["physics"]["warnings"])
                self.assertLess(result["support_loads"]["max_relative_residual"], 0.01)
                loads = {
                    r["support"]: r["force_n"]
                    for r in result["support_loads"]["vertical_contacts_n"]
                    if r["part"] == "beam"
                }
                weight = 9.81 * (0.165 if seed == 8 else 0.420)
                self.assertEqual(set(loads), {"pier", "pedestal"})
                self.assertGreater(min(loads.values()), weight * 0.10)
                self.assertAlmostEqual(sum(loads.values()), weight, delta=0.01)
                lifted = result["pad_history"][4]
                self.assertAlmostEqual(sum(lifted["downward_n"]), weight, delta=0.01)
                self.assertAlmostEqual(lifted["moment_y_nm"], -0.075 * 9.81 * 0.073, delta=0.001)
            wrong_side = run(TASK, seed ^ 1, 3, actions=actions)
            self.assertFalse(wrong_side["success"])

    def test_table_supported_partial_lift_and_out_of_order_guess_are_rejected(self):
        with closing(Trial(build(TASK, 1, 3))) as t:
            lib = joint_library(t)
        # The center reaches 20.2 mm, but a corner still loads the table.
        tipped = [0.001871, 0.594084, -0.130422, -2.079132, -0.171736, 2.679293, 0.832982, 34, 800]
        partial = lib["lift_beam"][:4] + [tipped] + lib["replace_beam"][2:]
        rest = commands(lib, "lift_pier", "place_left", "lift_beam", "span")
        for prefix in ([], partial):
            r = run(TASK, 1, 3, actions=prefix + rest)
            self.assertFalse(r["success"])
            self.assertEqual(r["reason"], "plan_ended")
            if prefix:
                self.assertGreaterEqual(r["trajectory"][4]["after"]["measurements"]["beam"][2], 20)
            self.assertLess(r["support_loads"]["max_relative_residual"], 0.01)
            self.assertAlmostEqual(r["final"]["measurements"]["beam"][2], 53, delta=0.5)
