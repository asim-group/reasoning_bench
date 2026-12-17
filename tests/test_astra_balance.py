"""Offline checks for Astra's Balance observations, schema and action boundary."""

import base64
import io
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from balance.layout import Layout, pair

from examples.astra import balance, worker
from reasoning_bench.policies import _wire_obs
from reasoning_bench.protocol import BALANCE, TASKS, make_trial, observation
from reasoning_bench.robots import robot_config, select_robot


def move(op="probe", cube=0, mm=80):
    return {"operation": op, "cube": cube, "distance_mm": mm}


class AstraBalanceTests(unittest.TestCase):
    def test_exactly_one_valid_command_or_stop(self):
        for level in (1, 2, 3, 4):
            obs = dict(pair(0, level=level)[0].public(), probes_left=1)
            distances = [80, 160, 240] if level == 1 else [50, 81, 250]
            self.assertEqual(balance.decode_plan({"moves": []}, obs=obs), "stop")
            for d in distances:
                data = {"moves": [move("place", 2, d)]}
                self.assertEqual(balance.decode_plan(data, obs=obs), f"place 2 {d}")
            for bad in (
                None,
                {},
                {"moves": [], "extra": 0},
                {"moves": "probe 0 80"},
                {"moves": [move(), move()]},
                {"moves": [dict(move(), hint=1)]},
                *({"moves": [move(cube=c)]} for c in (-1, 3, True, 2.0)),
                *({"moves": [move(mm=d)]} for d in (49, 251, "80", 80.0, False)),
                {"moves": [move("solve")]},
            ):
                with self.subTest(data=bad, level=level), self.assertRaises(ValueError):
                    balance.decode_plan(bad, obs=obs)
            if level == 1:
                with self.assertRaises(ValueError):
                    balance.decode_plan({"moves": [move(mm=81)]}, obs=obs)
            obs["probes_left"] = 0
            items = balance.schema(obs)["properties"]["moves"]["items"]
            self.assertEqual(items["properties"]["operation"]["enum"], ["place"])
            with self.assertRaises(ValueError):
                balance.decode_plan({"moves": [move()]}, obs=obs)

    def test_wrong_interface_rejected_before_deciding(self):
        decide = Mock()
        agent = balance.BalanceAgent(decide)
        obs = {"task": BALANCE, "track": "discrete"}
        for bad in (obs, dict(obs, rgb="x", task="other"), dict(obs, rgb="x", track="continuous")):
            with self.assertRaises(ValueError):
                agent.act(bad)
        decide.assert_not_called()

    def test_numeric_history_and_camera_recall_in_separate_episodes(self):
        robot, arm = select_robot(task=BALANCE)
        arm = robot_config(robot, arm, task=BALANCE)["arm"]
        layout = Layout(level=1, masses=(0.3, 0.1, 0.2))
        trial = make_trial("discrete", layout, task=BALANCE, robot=robot, arm=arm)
        self.addCleanup(trial.close)
        # Three genuine decision points, with distinct synthetic PNGs for headless CI.
        requests = []
        frames, traces = [], []
        for step, action in enumerate(("probe 1 160", "probe 0 80", "place 0 80")):
            obs = observation(
                trial, "discrete", TASKS[BALANCE].prompt, step, None, rgb=False, task=BALANCE
            )
            obs.update(rgb=np.full((8, 8, 3), step, np.uint8), layout="forbidden_marker")
            wired = _wire_obs(obs)
            frames.append(base64.b64decode(wired["rgb"]))
            traces.append(obs["needle_deg"])
            requests.append({"op": "act", "obs": wired})
            trial.step(action)
        self.assertTrue(trial.result()["success"])
        camera = [
            {"op": "act", "obs": {k: v for k, v in r["obs"].items() if k != "needle_deg"}}
            for r in requests
        ]
        sequence = [{"op": "reset"}, *requests, {"op": "reset"}, *camera]
        plans = [move("probe", 1, 160), move(), move("place")] * 2
        decisions = iter(enumerate(plans))

        def fake_cli(cmd, **kwargs):
            i, selected = next(decisions)
            step = i % 3
            schema = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
            self.assertEqual(schema["properties"]["moves"]["maxItems"], 1)
            pngs = [Path(cmd[j + 1]).read_bytes() for j, v in enumerate(cmd) if v == "--image"]
            prompt = kwargs["input"]
            self.assertIn(TASKS[BALANCE].prompt, prompt)
            self.assertNotIn("forbidden_marker", prompt)
            if step == 0:
                self.assertNotIn("probe 1 160", prompt)
            else:
                self.assertIn("probe 1 160", prompt)
            if i < 3:
                self.assertEqual(pngs, [frames[step]])
                for trace in traces[1 : step + 1]:
                    self.assertIn(json.dumps(trace), prompt)
            else:
                self.assertEqual(pngs, frames[1 : step + 1] or [frames[0]])
                self.assertNotIn("needle_deg", prompt)
                for trace in traces[1:]:
                    self.assertNotIn(json.dumps(trace), prompt)
            return subprocess.CompletedProcess(
                cmd, 0, json.dumps({"moves": [selected]}), f"model: {worker.MODEL}\n"
            )

        stream = io.StringIO("".join(json.dumps(r) + "\n" for r in sequence))
        with (
            patch("sys.stdin", stream),
            patch("sys.stdout", new_callable=io.StringIO) as out,
            patch("sys.stderr"),
            patch("examples.astra.worker.subprocess.run", side_effect=fake_cli) as run,
        ):
            worker.main()
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        expected = [
            {"ok": True},
            *({"action": a} for a in ("probe 1 160", "probe 0 80", "place 0 80")),
        ]
        self.assertEqual(replies, expected * 2)
        self.assertEqual(run.call_count, 6)

    def test_launcher(self):
        for args, mode in (
            (["--task", "balance", "--level", "4", "--live"], "RGB-Needle"),
            (["--task=balance", "--level=3", "--camera-only", "--live"], "RGB"),
        ):
            result = subprocess.run(
                ["sh", "examples/astra/run.sh", *args],
                env={**os.environ, "PYTHON": "/bin/echo"},
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn(f"--name GPT-6.3-Astra-Balance-{mode} ", result.stdout)
            self.assertIn("worker.py --rgb " + " ".join(args), result.stdout)
