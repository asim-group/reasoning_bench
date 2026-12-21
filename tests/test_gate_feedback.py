"""Small physical checks for the Escapement resolution audit."""

import json
import unittest
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from marble_maze.servo import ServoTrial

from tools.check_gate_feedback import compare, generate, replay, setup, sources, verify


class GateFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        trials = Path(__file__).resolve().parents[1] / "docs/research/trials"
        cls.runs = list(sources(trials))
        cls.actor, cls.meta, cls.case, cls.row = cls.runs[0]

    def test_matched_nominal_fixtures(self):
        for actor in ("Policy", "TimedPolicy"):
            cases = [case for name, _, case, _ in self.runs if name == actor]
            self.assertCountEqual(
                [(c.seed, c.layout.gate) for c in cases],
                [(s, sign) for s in (0, 3, 364) for sign in (-1, 1)],
            )

    def test_two_solver_steps_per_millisecond_hold_each_motor_target(self):
        for dt in (1000, 500):
            with self.subTest(dt=dt), ExitStack() as stack:
                t, gate = setup(stack, self.meta, self.case, self.row, dt)
                targets = []
                step = gate.advance

                def record(targets=targets, t=t, step=step):
                    targets.append(t.data.ctrl.copy())
                    step()

                gate.advance = record
                t.step([1, 1, 0.001] + [0.0] * 9)
                self.assertAlmostEqual(t.data.time, 0.050)
                self.assertEqual(len(targets), 50_000 // dt)
                self.assertEqual(len(np.unique(np.array(targets)[:, 0])), 50)
                if dt == 500:
                    np.testing.assert_array_equal(targets[::2], targets[1::2])

    def test_public_feedback_and_renderless_replay(self):
        frames = [np.full((2, 2, 3), k, dtype=np.uint8) for k in range(3)]
        with (
            patch.object(ServoTrial, "image", side_effect=frames),
            patch("examples.turnstile_marble.Policy") as policy,
        ):
            commands = [[1, 1] + [0.0] * 10, [0.0] * 12]
            policy.return_value.act.side_effect = [*commands, "stop"]
            data = generate("Policy", self.meta, self.case, self.row)
            calls = policy.return_value.act.call_args_list
            self.assertEqual(len(calls), 3)
            for i, call in enumerate(calls):
                (obs,) = call.args
                self.assertFalse({"gate", "layout", "marble", "case", "stop", "state"} & obs.keys())
                self.assertEqual(obs["time_ms"], 50 * i)
                np.testing.assert_array_equal(obs["rgb"], frames[i])
                self.assertEqual(len(obs["rgb_history"]), i)
        with patch.object(ServoTrial, "image", side_effect=AssertionError("Unexpected RGB")):
            out = replay(self.meta, self.case, self.row, 500, commands, data["outcome"])
            self.assertEqual(out["reason"], "stopped")
            self.assertEqual(
                out["commands_sha256"], sha256(json.dumps(commands).encode()).hexdigest()
            )
            data["outcome"]["goal_error_mm"] += 1
            with self.assertRaisesRegex(ValueError, "changed goal_error_mm"):
                replay(self.meta, self.case, self.row, 500, commands, data["outcome"])

    def test_reject_swapped_controller_or_stop_before_replay(self):
        valid = {
            "case": self.case.id,
            "actor": self.actor,
            "stop": self.case.layout.gate,
            "step_us": 500,
        }
        for change in ({"actor": "TimedPolicy"}, {"stop": -valid["stop"]}, {"step_us": 1000}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "identity"):
                compare(self.actor, self.meta, self.case, self.row, {**valid, **change})

    def test_hash_verification_covers_both_trajectories(self):
        row = {
            "actor": self.actor,
            "case": self.case.id,
            "nominal": {"commands_sha256": "a" * 64},
            "fine": {"commands_sha256": "b" * 64},
        }
        data = {"runs": [row]}
        verify(data, json.loads(json.dumps(data)))
        for key in ("nominal", "fine"):
            corrupted = {"runs": [{**row, key: {"commands_sha256": "0" * 64}}]}
            with self.assertRaisesRegex(ValueError, f"{key} command hash changed"):
                verify(data, corrupted)


if __name__ == "__main__":
    unittest.main()
