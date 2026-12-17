"""Exercise the automatic tilt worker offline with real SO-101 tray measurements."""

import io
import json
import math
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.astra import tilt, tray, worker
from reasoning_bench.protocol import FOUR_MARBLES, TASKS, make_trial, observation
from reasoning_bench.robots import select_robot


class AstraFourMarblesTests(unittest.TestCase):
    def test_launcher(self):
        for flags in (["--task", FOUR_MARBLES], [f"--task={FOUR_MARBLES}"]):
            output = subprocess.run(
                ["sh", "examples/astra/run.sh", *flags, "--live"],
                env={**os.environ, "PYTHON": "/bin/echo"},
                text=True,
                capture_output=True,
                check=True,
            ).stdout
            self.assertIn("--name GPT-6.3-Astra-Four-Marbles-Direct-Tilt ", output)
            self.assertIn("worker.py --rgb " + " ".join(flags) + " --live", output)

    def test_pickup_then_model_pulses_and_measured_history(self):
        spec = TASKS[FOUR_MARBLES]
        robot, arm = select_robot(task=FOUR_MARBLES)
        trial = make_trial(
            "continuous", spec.cases()[0].layout, task=FOUR_MARBLES, robot=robot, arm=arm
        )
        self.addCleanup(trial.close)
        requests, expected = [], []

        def sense():
            obs = observation(
                trial, "continuous", spec.prompt, trial.steps, None, rgb=False, task=FOUR_MARBLES
            )
            # Use a placeholder camera payload to keep the test independent of OpenGL.
            obs.update(rgb="aW1hZ2U=", layout="hidden_geometry")
            requests.append({"op": "act", "obs": obs})
            return obs

        def apply(action):
            sense()
            expected.append({"action": action})
            trial.step(action)

        for _ in range(30):
            if trial.grasped and trial.proprio()[2] >= 0.06:
                break
            apply(tray.handles(0.064 if trial.grasped else 0))
        self.assertTrue(trial.lifted)
        first = len(requests)
        pulses = [
            {"roll_deg": 1.5, "pitch_deg": -1, "ticks": 3},
            {"roll_deg": -1, "pitch_deg": 0.5, "ticks": 2},
        ]
        history = []
        for pulse in pulses:
            for _ in range(pulse["ticks"]):
                apply(
                    tray.handles(
                        0.064, math.radians(pulse["roll_deg"]), math.radians(pulse["pitch_deg"])
                    )
                )
            history.append(
                {
                    **pulse,
                    "marbles_after": trial.marbles(),
                    "occupied_after": trial.occupied(),
                    "proprio_after": trial.proprio(),
                }
            )
        after = sense()
        requests.extend([{"op": "reset"}, requests[first]])
        expected.extend([{"action": "stop"}, {"ok": True}, {"action": "stop"}])
        initial = requests[first]["obs"]
        decisions = iter(((initial, [], pulses), (after, history, []), (initial, [], [])))

        def fake_cli(cmd, **kwargs):
            obs, prior, moves = next(decisions)
            schema = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
            self.assertEqual(schema, tilt.SCHEMA)
            self.assertEqual(Path(cmd[cmd.index("--image") + 1]).read_bytes(), b"image")
            prompt = kwargs["input"]
            self.assertIn(spec.prompt, prompt)
            self.assertNotIn("hidden_geometry", prompt)
            self.assertNotIn("6 by 6", prompt)
            for key in ("marbles", "pockets", "occupied", "proprio", "wrist_load_n"):
                self.assertIn(f'"{key}": {json.dumps(obs[key])}', prompt)
            self.assertIn(json.dumps(prior), prompt)
            self.assertIs("marbles_after" in prompt, bool(prior))
            return subprocess.CompletedProcess(
                cmd, 0, json.dumps({"moves": moves}), f"model: {worker.MODEL}\n"
            )

        stream = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
        with (
            patch("sys.stdin", stream),
            patch("sys.stdout", new_callable=io.StringIO) as out,
            patch("sys.stderr"),
            patch("examples.astra.worker.subprocess.run", side_effect=fake_cli) as run,
        ):
            worker.main()
        self.assertEqual(run.call_count, 3)
        self.assertEqual([json.loads(s) for s in out.getvalue().splitlines()], expected)
