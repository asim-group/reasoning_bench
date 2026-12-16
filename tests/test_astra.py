"""Exercise Astra's plan boundary and the real Linked Mazes executor offline."""

import json
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

import numpy as np
from linked_mazes.suites import cases

from examples.astra.worker import MODEL, Agent, decide, decode_plan
from reasoning_bench.policies import _wire_obs
from reasoning_bench.protocol import PROMPT, make_trial, observation
from reasoning_bench.robots import select_robot
from reasoning_bench.runner import episode


def wire(trial, step=0, moved=None):
    obs = observation(trial, "discrete", PROMPT, step, moved, rgb=False)
    return _wire_obs({**obs, "rgb": np.zeros((8, 8, 3), np.uint8)})


class AstraTests(unittest.TestCase):
    def test_decodes_all_six_moves_in_order(self):
        names = ["both_right", "blue_up", "orange_down", "blue_down", "orange_up"]
        self.assertEqual(decode_plan({"moves": names}), ">uDdU")
        self.assertEqual(decode_plan({"moves": ["both_left"]}), "<")
        self.assertEqual(decode_plan({"moves": []}), "")

    def test_rejects_malformed_or_oversized_plans(self):
        for data in (
            None,
            [],
            {},
            {"moves": [], "extra": True},
            {"moves": None},
            {"moves": "orange_up"},
            {"moves": [1]},
            {"moves": [[]]},
            {"moves": ["both_right", "stop"]},
            {"moves": ["blue_Up"]},
            {"moves": [">"]},
            {"moves": ["both_left"] * 6},
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                decode_plan(data)

    def test_blocked_move_discards_queue_and_empty_plan_stops(self):
        calls = []
        plans = iter(["<U", "Du", ""])

        def decide(obs, history):
            calls.append((obs["step"], obs["moved"], obs["state"], [h["move"] for h in history]))
            return next(plans)

        agent = Agent(decide)
        agent.reset()
        robot, arm = select_robot()
        # Only the camera is synthetic. The first move hits the left boundary.
        with patch("linked_mazes.sim.Trial.image", return_value=np.zeros((8, 8, 3), np.uint8)):
            result = episode(
                cases("smoke")[0],
                "discrete",
                PROMPT,
                True,
                lambda obs: agent.act(_wire_obs(obs)),
                robot=robot,
                arm=arm,
            )
        self.assertEqual(result["actions"], ["<", "D", "u"])
        self.assertEqual(result["blocked_at"], [1])
        self.assertEqual(result["reason"], "stopped")
        self.assertEqual(
            calls,
            [
                (0, None, [0, 2, 2], []),
                (1, False, [0, 2, 2], ["<"]),
                (3, True, [0, 1, 3], ["<", "D", "u"]),
            ],
        )

    def test_requires_discrete_linked_mazes_with_rgb_before_deciding(self):
        decide = Mock()
        agent = Agent(decide)
        obs = {"task": "linked-mazes", "track": "discrete"}
        for invalid in (
            obs,
            dict(obs, rgb="x", track="continuous"),
            dict(obs, rgb="x", task="other"),
        ):
            with self.subTest(obs=invalid), self.assertRaises(ValueError):
                agent.act(invalid)
        decide.assert_not_called()

    @patch("examples.astra.worker.subprocess.run")
    def test_decide_uses_ephemeral_image_request_and_checks_reported_model(self, run):
        trial = make_trial("discrete", cases("smoke")[0].layout)
        self.addCleanup(trial.close)
        obs = wire(trial)

        def fake_cli(cmd, **kwargs):
            self.assertIn("--ephemeral", cmd)
            self.assertIn("--ignore-user-config", cmd)
            self.assertEqual(cmd[cmd.index("--model") + 1], MODEL)
            self.assertEqual(cmd[cmd.index("--sandbox") + 1], "read-only")
            image = Path(cmd[cmd.index("--image") + 1])
            self.assertTrue(image.read_bytes().startswith(b"\x89PNG"))
            schema = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
            self.assertEqual(schema["properties"]["moves"]["maxItems"], 5)
            self.assertIn(obs["prompt"], kwargs["input"])
            return CompletedProcess(cmd, 0, '{"moves":["blue_up"]}', f"model: {MODEL}\n")

        run.side_effect = fake_cli
        with patch("sys.stderr"):
            self.assertEqual(decide(obs, []), "u")
        run.side_effect = None
        run.return_value = CompletedProcess([], 0, '{"moves":["blue_up"]}', "model: other\n")
        with self.assertRaisesRegex(RuntimeError, "model"):
            decide(obs, [])

    def test_reset_forgets_history_and_unexecuted_moves(self):
        trial = make_trial("discrete", cases("smoke")[0].layout)
        self.addCleanup(trial.close)
        plans = iter(["Du>", "U"])

        def decide(obs, history):
            self.assertFalse(history)
            return next(plans)

        agent = Agent(decide)
        initial = wire(trial)
        self.assertEqual(agent.act(initial), "D")
        self.assertEqual(agent.act(wire(trial, 1, trial.move("D"))), "u")
        agent.reset()
        self.assertEqual(agent.act(initial), "U")
