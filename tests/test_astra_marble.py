"""Test Astra's tray skills with scripted decisions and real two-arm dynamics."""

import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

import numpy as np
from marble_maze.layout import cases, xy

from examples.astra import worker
from examples.astra.tray import SKILLS, TrayAgent, decode_plan
from reasoning_bench.policies import _wire_obs
from reasoning_bench.protocol import MARBLE, TASKS, make_trial, observation
from reasoning_bench.robots import select_robot

# Test fixtures for seed 0. No map or path planner is passed to the agent.
ROUTES = {"A": "UUURDRUUURDRUR", "B": "RRURDRUULURRUU"}
DIRECTIONS = {"U": "up", "D": "down", "L": "left", "R": "right"}
PNG = _wire_obs({"rgb": np.zeros((8, 8, 3), np.uint8)})["rgb"]


def observe(trial):
    obs = observation(
        trial, "continuous", TASKS[MARBLE].prompt, trial.steps, None, rgb=False, task=MARBLE
    )
    return {**obs, "rgb": PNG}


class AstraMarbleTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stderr(io.StringIO()))

    def trial(self, variant="A"):
        layout = next(case.layout for case in cases("smoke") if case.variant == variant)
        robot, arm = select_robot("so101", task=MARBLE)
        trial = make_trial("continuous", layout, task=MARBLE, robot=robot, arm=arm)
        self.addCleanup(trial.close)
        return trial

    def test_decodes_only_short_tray_plans(self):
        moves = ["pick_up", "up", "down", "left", "right"]
        self.assertEqual(decode_plan({"moves": moves}), moves)
        self.assertEqual(decode_plan({"moves": []}), [])
        for bad in (
            None,
            {},
            {"moves": [], "extra": 1},
            {"moves": "up"},
            {"moves": [None]},
            {"moves": [[]]},
            {"moves": ["UP"]},
            {"moves": ["right", "stop"]},
            {"moves": ["up"] * 6},
        ):
            with self.subTest(plan=bad), self.assertRaises(ValueError):
                decode_plan(bad)

    def test_invalid_observations_never_reach_the_decision_callback(self):
        obs = observe(self.trial())
        decide = Mock()
        agent = TrayAgent(decide)
        missing_rgb = obs.copy()
        del missing_rgb["rgb"]
        for bad in (dict(obs, task="linked-mazes"), dict(obs, track="discrete"), missing_rgb):
            with self.assertRaises(ValueError):
                agent.act(bad)
        decide.assert_not_called()

    @patch("examples.astra.worker.subprocess.run")
    def test_worker_exposes_tray_skills_and_keeps_actuator_loop_local(self, run):
        trial = self.trial()
        obs = observe(trial)
        obs["robot"]["private_marker"] = "excluded_joint_metadata"

        def fake_cli(cmd, **kwargs):
            schema = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
            self.assertEqual(schema["properties"]["moves"]["items"]["enum"], SKILLS)
            prompt = kwargs["input"]
            self.assertIn(obs["prompt"], prompt)
            self.assertIn('"marble":', prompt)
            self.assertNotIn("excluded_joint_metadata", prompt)
            return CompletedProcess(
                cmd, 0, '{"moves":["pick_up","up"]}', f"model: {worker.MODEL}\n"
            )

        run.side_effect = fake_cli
        requests = [{"op": "reset"}, {"op": "act", "obs": obs}]
        trial.step([1, 1, -1, -1, 0])
        requests.append({"op": "act", "obs": observe(trial)})
        stream = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
        with patch("sys.stdin", stream), patch("sys.stdout", new_callable=io.StringIO) as out:
            worker.main()
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(replies[0], {"ok": True})
        self.assertEqual(replies[1]["action"], [1, 1, -1, -1, 0])
        self.assertEqual(len(replies[2]["action"]), 5)
        run.assert_called_once()

    def test_reset_interrupts_pickup_and_empty_plan_stops(self):
        trial = self.trial()
        obs = observe(trial)
        agent = TrayAgent(Mock(side_effect=[["pick_up", "up"], []]))
        trial.step(agent.act(obs))
        agent.reset()
        self.assertEqual(agent.act(obs), "stop")

    def test_roll_cannot_skip_pickup(self):
        agent = TrayAgent(Mock(return_value=["up"]))
        with self.assertRaisesRegex(ValueError, "pick_up"):
            agent.act(observe(self.trial()))

    def test_scripted_routes_reach_the_goal_on_both_variants(self):
        for variant, route in ROUTES.items():
            with self.subTest(variant=variant):
                trial = self.trial(variant)
                initial = np.reshape(observe(trial)["robot"]["qpos"], (2, 5))
                moves = ["pick_up", *(DIRECTIONS[step] for step in route)]
                plans = [moves[i : i + 5] for i in range(0, len(moves), 5)]
                agent = TrayAgent(Mock(side_effect=plans + [[]]))
                agent.reset()
                while not trial.done:
                    action = agent.act(observe(trial))
                    self.assertNotEqual(action, "stop", trial.result())
                    trial.step(action)
                self.assertEqual(trial.reason, "success", trial.result())
                self.assertEqual(trial.dwell, 400)
                self.assertTrue(trial.grasped and trial.lifted)
                final = np.reshape(observe(trial)["robot"]["qpos"], (2, 5))
                self.assertTrue(np.all(np.linalg.norm(final - initial, axis=1) > 0.01))

    def test_stalled_move_discards_the_remaining_plan(self):
        trial = self.trial()
        # The wall above (1, 0) blocks "up". A stale "right" would reach (2, 0).
        decide = Mock(side_effect=[["pick_up", "right", "up", "right"], []])
        agent = TrayAgent(decide)
        agent.reset()
        while not trial.done:
            action = agent.act(observe(trial))
            if action == "stop":
                break
            trial.step(action)
        self.assertFalse(trial.done, trial.result())
        self.assertEqual(decide.call_count, 2)
        self.assertTrue(trial.lifted)
        self.assertGreater(trial.contact_steps, 0)
        np.testing.assert_allclose(trial.marble()[:2], xy((1, 0)), atol=0.004)
