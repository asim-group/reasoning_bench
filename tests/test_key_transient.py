"""Pad-only short contacts, including one real probe lost during settling."""

import json
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
from lab.core import Trial
from lab.experiment import decision_request, joint_options, run, sense
from lab.keyhole_track import build, enclosed
from lab.pads import TransientPads

TASK = "keyhole-track"
ARCHIVE = Path(__file__).resolve().parents[1] / "docs/research/trials/key-feel-servo-001"


class TransientTests(unittest.TestCase):
    def test_brief_contact_can_end_at_last_sample_and_resets_each_command(self):
        with closing(Trial(build(TASK, 192, 3))) as t:
            pads = TransientPads(t.model, 0.001)
            for duration, start, strength, expected in (
                (120, 0, 2, [-1.0, 1.0]),
                (120, 115, 2, [-1.0, 1.0]),
                (120, 0, 0.1, [0.0, 0.0]),
                (9, 0, 4, [0.0, 0.0]),
                (120, 0, 0, [0.0, 0.0]),
            ):
                pads.begin_command()
                for step in range(duration):
                    pads.begin_step()
                    if start <= step < start + 5:
                        pads.current[:, 1] = [-strength, strength]
                pads.finish_command()
                self.assertEqual(pads.history[-1]["transient_downward_n"], expected)
            self.assertEqual(pads.history[0]["downward_n"], [0.0, 0.0])

    def test_no_new_pickup_signal_or_privileged_observation(self):
        self.assertFalse(enclosed(191))
        self.assertFalse(enclosed(208))
        replies = []
        for seed in range(192, 196):
            with closing(Trial(build(TASK, seed, 3))) as t:
                t.budget = 25
                t.pads = TransientPads(t.model, t.dt)
                history = []
                for action in joint_options(t)["waypoint_library"]["lift"]:
                    t.act(action)
                    history.append({"action": action, "after": sense(t)})
                role, payload, _ = decision_request(t, history, "servo", None, camera_only=True)
                self.assertIn("transient_downward_n", role)
                obs = json.loads(payload)
                self.assertNotIn("waypoint_library", obs)
                self.assertNotIn("measurements", obs["observation"])
                self.assertEqual(obs["pad_history"][-1]["transient_downward_n"], [0.0, 0.0])
                replies.append(payload)
        self.assertEqual(len(set(replies)), 1)

    def test_recover_glance_without_changing_physics(self):
        episode = json.loads((ARCHIVE / "keyhole-track-0160/episode.json").read_bytes())
        commands = [s["action"] for s in episode["trajectory"]]
        for dt in (0.002, 0.001):
            for seed in (192, 193):
                result = run(TASK, seed, 3, actions=commands, dt=dt, interface="servo", rgb=False)
                # Compare paired runs on the same host. Different CPU builds can
                # round joint readings to opposite sides of a six-decimal bin.
                original = run(
                    TASK, seed - 32, 3, actions=commands, dt=dt, interface="servo", rgb=False
                )
                for k in ("trajectory", "passage", "scene", "physics", "reason"):
                    self.assertEqual(result[k], original[k])
                pad = result["pad_history"][9]
                self.assertEqual(result["sensor_profile"], "key-transient-v1")
                if seed == 192:
                    self.assertEqual(result["reason"], "gate_limit")
                    self.assertGreater(abs(np.diff(pad["transient_downward_n"])[0]), 2)
                    self.assertLess(abs(np.diff(pad["downward_n"])[0]), 0.05)
                    if dt == 0.002:
                        self.assertEqual(result["scene"], episode["scene"])
                        self.assertEqual([s["action"] for s in result["trajectory"]], commands)
                else:
                    self.assertEqual(pad["transient_downward_n"], [0.0, 0.0])
