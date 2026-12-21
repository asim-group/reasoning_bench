"""Physical and bookkeeping checks for the offline Turnstile replay."""

import unittest
from contextlib import closing
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.layout import cases
from marble_maze.servo import ServoTrial

from reasoning_bench.protocol import MARBLE, make_trial
from reasoning_bench.robots import select_robot
from tools.check_turnstile import Gate, Timeline, compare, finish


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task=MARBLE)
        cls.cases = cases(maze="turnstile")

    def trial(self, case):
        return make_trial(
            "servo", case.layout, task=MARBLE, robot="urdf", arm=self.arm, camera_only=True
        )

    def test_matched_and_crossed_terminate_without_rendering(self):
        for maze in ("turnstile", "escapement"):
            with self.subTest(maze=maze):
                self.check_short_episode(cases(maze=maze))

    def check_short_episode(self, pair):
        meta = {"robot": "urdf", "arm": self.arm, "occlusion": "none"}
        entries = []
        for i, case in enumerate(pair):
            actions = [[1, 1] + [0.0] * 10, [-1, 1] + [0.0] * 10]
            if i:
                actions.insert(1, [0.0] * 12)
            with closing(self.trial(case)) as t:
                for command in actions:
                    t.step(command)
                entries.append((case, dict(t.result(), actions=actions)))
        with patch.object(ServoTrial, "image", side_effect=AssertionError("Unexpected RGB")):
            row = compare(meta, entries, images=False, swap=False)
        self.assertEqual(row["first_difference_step"]["action"], 1)
        self.assertIsNone(row["first_difference_step"]["robot"])
        self.assertEqual(row["rendered_pairs"], 0)
        for i, trace in enumerate(row["traces"]):
            self.assertEqual(trace["matched"]["steps"], 2 + i)
            self.assertEqual(trace["crossed"]["steps"], 3 - i)
            self.assertEqual(trace["crossed"]["reason"], "released")
            self.assertEqual(trace["after_hold"], trace["crossed"])
        entries[0][1]["scene_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Changed scene"):
            compare(meta, entries, images=False, swap=False)

    def test_image_swap_keeps_own_proprioception(self):
        class Reader:
            def act(self, packet):
                return [float(packet["rgb"][0, 0, 0]) / 100, packet["proprio"][0]]

        actions = [[[0.01, 3]], [[0.02, 4]]]
        with patch("examples.turnstile_marble.Policy", Reader):
            timeline = Timeline(actions, True, True, "turnstile_marble.py:Policy")
        frames = [np.full((2, 2, 3), k, dtype=np.uint8) for k in (1, 2)]
        packets = [{"proprio": [k]} for k in (3, 4)]
        timeline.compare_predictions(0, packets, frames, [a[0] for a in actions])
        swap = timeline.data["image_swap"]
        self.assertEqual(swap["first_changed_command"], 0)
        self.assertEqual(swap["own_max_error"], [0, 0])
        self.assertEqual(swap["swapped_vs_opposite_max_error"], [1, 1])

    def test_forward_crossing_and_normal_impulse_require_the_correct_stop(self):
        # A controlled contact on a level tray isolates the monitor from the
        # visual policy. The two fixtures receive identical initial momentum.
        outcome = {}
        for case in self.cases:
            with closing(self.trial(case)) as t:
                g = Gate(t)
                forward = np.eye(2)[g.axis]
                right = np.array([forward[1], -forward[0]])
                ball = t.data.joint("marble")
                ball.qpos[:2] = t.model.body_pos[g.pivot, :2] - 0.010 * forward + 0.009 * right
                ball.qvel[:2] = 0.05 * forward
                ball.qvel[3:5] = -(0.05 / 0.006) * right
                mj.mj_forward(t.model, t.data)
                t.local = t._local()
                t.step_limit = 12
                with patch.object(t, "_integrate", g.step):
                    row = finish(t, g, [[0.0] * 12], hold=True)
                self.assertEqual(row["crossed"]["steps"], 1)
                self.assertEqual(row["after_hold"]["reason"], "control_budget")
                self.assertEqual(row["after_hold"]["steps"], 12)
                outcome[case.layout.gate] = row["after_hold"]
        for trace in outcome.values():
            self.assertIsNotNone(trace["first_ball_vane_ms"])
            self.assertGreater(trace["normal_impulse_mns"], 0)
        self.assertIsNotNone(outcome[1]["first_clear_ms"])
        self.assertIsNone(outcome[-1]["first_clear_ms"])
        self.assertLess(outcome[-1]["max_forward_mm"], -6)

    def test_handoff_exchanges_the_previous_two_images_with_the_current_view(self):
        class Reader:
            def act(self, obs):
                if not obs["start_at_gate"] or obs["step"] != 3:
                    raise AssertionError("Controller used during scripted approach")
                return [int(f[0, 0, 0]) for f in (*obs["rgb_history"], obs["rgb"])]

        class Trial:
            def __init__(self, base):
                self.base = base

            def image(self):
                return np.full((2, 2, 3), self.base + self.steps, dtype=np.uint8)

        actions = [[None] * 3 + [[1, 2, 3]], [None] * 3 + [[5, 6, 7]]]
        with patch("examples.turnstile_marble.EarlyRetreat", Reader):
            timeline = Timeline(actions, True, True, "turnstile_marble.py:EarlyRetreat", takeover=3)
        a, b = Trial(0), Trial(4)
        with (
            patch("tools.check_turnstile.packet", return_value={}),
            patch("tools.check_turnstile.same_pose", return_value=False),
        ):
            for step in range(4):
                a.steps = b.steps = step
                timeline.observe(a, b)
        swap = timeline.data["image_swap"]
        self.assertEqual(swap["first_changed_command"], 3)
        self.assertEqual(swap["own_max_error"], [0, 0])
        self.assertEqual(swap["swapped_vs_opposite_max_error"], [0, 0])
        self.assertEqual(timeline.data["rendered_pairs"], 3)


if __name__ == "__main__":
    unittest.main()
