"""Verify direct Astra tilt requests offline, including real SO-101 pickup."""

import io
import json
import math
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from marble_maze.layout import cases

from examples.astra import tilt, tray, worker
from reasoning_bench.protocol import MARBLE, TASKS, make_trial, observation
from reasoning_bench.robots import select_robot

RIGHT = {"roll_deg": 0, "pitch_deg": 8, "ticks": 5}
BRAKE = {"roll_deg": -1.5, "pitch_deg": -2, "ticks": 2}


class DirectTiltTests(unittest.TestCase):
    def test_strict_numeric_bounds_and_duration(self):
        for moves in ([], [RIGHT, BRAKE, dict(RIGHT, ticks=1, roll_deg=-8)]):
            self.assertEqual(tilt.decode_plan({"moves": moves}), moves)
        for invalid in (
            None,
            {},
            {"moves": [], "extra": 0},
            {"moves": [RIGHT] * 4},
            {"moves": ["right"]},
            {"moves": [dict(RIGHT, stop=False)]},
            {"moves": [{"pitch_deg": 8, "ticks": 5}]},
            *({"moves": [dict(RIGHT, ticks=t)]} for t in (0, 6, 1.5, True)),
            *({"moves": [dict(RIGHT, roll_deg=r)]} for r in (-8.01, True, math.nan, "2")),
            {"moves": [dict(RIGHT, pitch_deg=math.inf)]},
        ):
            with self.subTest(data=invalid), self.assertRaises(ValueError):
                tilt.decode_plan(invalid)

    def test_pickup_then_exact_pulses_until_next_decision(self):
        for maze in ("classic", "precision"):
            with self.subTest(maze=maze):
                self._apply_pulses(cases(maze=maze)[0].layout)

    def _apply_pulses(self, layout):
        robot, arm = select_robot("so101", task=MARBLE)
        trial = make_trial("continuous", layout, task=MARBLE, robot=robot, arm=arm)
        self.addCleanup(trial.close)

        def sense():
            obs = observation(
                trial, "continuous", TASKS[MARBLE].prompt, trial.steps, None, rgb=False, task=MARBLE
            )
            return {**obs, "rgb": "dummy"}

        decide = Mock(side_effect=[[RIGHT, BRAKE], []])
        agent = tilt.TiltAgent(decide)
        for _ in range(30):
            if trial.grasped and trial.proprio()[2] >= 0.06:
                break
            trial.step(agent.act(sense()))
        self.assertTrue(trial.lifted)
        decide.assert_not_called()
        history = []
        for pulse in (RIGHT, BRAKE):
            expected = tray.handles(
                0.064, math.radians(pulse["roll_deg"]), math.radians(pulse["pitch_deg"])
            )
            for _ in range(pulse["ticks"]):
                action = agent.act(sense())
                self.assertEqual(action, expected)
                trial.step(action)
            history.append({**pulse, "marble_after": trial.marble()})
        decide.assert_called_once()
        self.assertEqual(agent.act(sense()), "stop")
        self.assertEqual(decide.call_args.args[1], history)

    @patch("examples.astra.worker.subprocess.run")
    def test_worker_applies_model_pulse_even_at_goal_and_discards_it_on_reset(self, run):
        obs = {
            "task": MARBLE,
            "track": "continuous",
            "prompt": TASKS[MARBLE].prompt,
            "step": 25,
            "remaining": 575,
            "rgb": "aW1hZ2U=",
            "grips": [True, True],
            "grasped": True,
            "proprio": [0.064] * 3 + [0.0] * 4,
            "wrist_load_n": [0.9, 0.9],
            "marble": [0.09, 0.09, 0, 0],
            "layout": "secret_geometry",
        }

        def fake_cli(cmd, **kwargs):
            schema = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
            self.assertEqual(schema, tilt.SCHEMA)
            self.assertIn("--image", cmd)
            self.assertIn('"marble":', kwargs["input"])
            self.assertNotIn("secret_geometry", kwargs["input"])
            return subprocess.CompletedProcess(
                cmd, 0, json.dumps({"moves": [RIGHT]}), f"model: {worker.MODEL}\n"
            )

        run.side_effect = fake_cli
        requests = [
            {"op": "act", "obs": dict(obs, task="linked-mazes")},
            {"op": "reset"},
            {"op": "act", "obs": obs},
            {"op": "reset"},
            {"op": "act", "obs": dict(obs, grasped=False)},
        ]
        stream = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
        with patch("sys.stdin", stream), patch("sys.stdout", new_callable=io.StringIO) as out:
            worker.main(direct_tilt=True)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertIn("--direct-tilt requires", replies[0]["error"])
        self.assertEqual(replies[2]["action"], tray.handles(0.064, pitch=math.radians(8)))
        self.assertEqual(replies[4]["action"], tray.handles(0))
        run.assert_called_once()

    def test_launcher_passes_direct_tilt_only_to_marble_worker(self):
        def launch(*args):
            return subprocess.run(
                ["sh", "examples/astra/run.sh", *args],
                env={**os.environ, "PYTHON": "/bin/echo"},
                text=True,
                capture_output=True,
                check=False,
            )

        direct = launch("--direct-tilt", "--task", MARBLE, "--maze", "precision", "--live")
        self.assertEqual(direct.returncode, 0, direct.stderr)
        self.assertIn("GPT-6.3-Astra-Direct-Tilt", direct.stdout)
        self.assertIn(
            "worker.py --direct-tilt --rgb --task marble-maze --maze precision --live",
            direct.stdout,
        )
        for task in ("linked-mazes", "marble-maze"):
            regular = launch(f"--task={task}")
            self.assertEqual(regular.returncode, 0, regular.stderr)
            self.assertIn("--rgb", regular.stdout)
            self.assertNotIn("--direct-tilt", regular.stdout)
        error = launch("--task=linked-mazes", "--direct-tilt")
        self.assertEqual(error.returncode, 2)
        self.assertIn("--direct-tilt requires --task marble-maze", error.stderr)
