"""Exercise Blind Keys plan validation, sensor processing and worker isolation offline."""

import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

import numpy as np
from blind_keys.control import KeyTrial
from blind_keys.layout import pair

from examples.astra import worker
from examples.astra.keys import KeyAgent, decode_plan, instructions, measurements
from reasoning_bench.protocol import BLIND, TASKS, observation


def observe(trial):
    return observation(
        trial, "discrete", TASKS[BLIND].prompt, trial.steps, None, rgb=False, task=BLIND
    )


class AstraKeyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stderr(io.StringIO()))

    def trial(self, sensors):
        trial = KeyTrial(pair(0)[0], sensors=sensors)
        self.addCleanup(trial.close)
        return trial

    def test_up_to_six_exact_tap_or_play_commands(self):
        for verb in ("tap", "play"):
            batch = [f"{verb} {i}" for i in range(6)]
            self.assertEqual(decode_plan({"moves": batch}), batch)
        self.assertEqual(decode_plan({"moves": []}), [])
        for bad in (
            None,
            {},
            {"moves": [], "order": []},
            {"moves": "tap 0"},
            {"moves": ["tap 0"] * 7},
            *({"moves": [m]} for m in (None, [], "tap -1", "play 6", "tap 0\n", "press 2", "stop")),
        ):
            with self.subTest(plan=bad), self.assertRaises(ValueError):
                decode_plan(bad)

    def test_force_windows_and_audio_power_are_independent(self):
        # A two-tone signal puts 80% of its power in band 10 and 20% in band 29.
        t = np.arange(1600) / 8000
        audio = (0.6 * np.sin(2 * np.pi * 525 * t) + 0.3 * np.sin(2 * np.pi * 1475 * t)).tolist()
        touch = np.repeat(np.arange(20), 20).astype(float)
        touch[::2] += 1
        touch = touch.tolist()
        force = measurements({"touch": touch})
        sound = measurements({"audio": audio})
        self.assertEqual(set(force), {"touch_n"})
        self.assertEqual(set(sound), {"audio_pct"})
        np.testing.assert_allclose(force["touch_n"], np.arange(20) + 0.5)
        expected = np.zeros(80)
        expected[[10, 29]] = [80, 20]
        np.testing.assert_allclose(sound["audio_pct"], expected, atol=0.1)
        self.assertEqual(measurements({"audio": audio, "touch": touch}), force | sound)
        self.assertEqual(measurements({"audio": [0.0] * 1600}), {"audio_pct": [0.0] * 80})

    def test_invalid_channels_and_signals_do_not_reach_model(self):
        trial = self.trial("touch")
        obs = observe(trial)
        decide = Mock(return_value=["tap 4", "tap 0"])
        agent = KeyAgent(decide)
        for bad in (
            dict(obs, rgb="unexpected"),
            dict(obs, task="linked-mazes"),
            dict(obs, track="continuous"),
            observe(self.trial("none")),
        ):
            with self.assertRaises(ValueError):
                agent.act(bad)
        decide.assert_not_called()
        trial.step(agent.act(obs))
        after = observe(trial)
        for bad in (
            dict(after, audio=[0] * 1600),
            dict(after, touch=[0] * 399),
            dict(after, touch=[float("nan")] * 400),
        ):
            with self.assertRaises(ValueError):
                agent.act(bad)
        decide.assert_called_once()

    def test_queue_records_every_press_and_reset_discards_old_plan(self):
        trial = self.trial("touch")
        initial = observe(trial)
        decide = Mock(side_effect=[["tap 4", "tap 0"], ["tap 2", "tap 1"], []])
        agent = KeyAgent(decide)
        expected = []
        for action in ("tap 4", "tap 0"):
            self.assertEqual(agent.act(observe(trial)), action)
            trial.step(action)
            expected.append({"action": action, **measurements(observe(trial))})
        self.assertEqual(decide.call_count, 1)
        self.assertEqual(agent.act(observe(trial)), "tap 2")
        self.assertEqual(decide.call_args.args[1], expected)
        agent.reset()
        self.assertEqual(agent.act(initial), "stop")
        self.assertEqual(decide.call_args.args[1], [])

    @patch("examples.astra.worker.subprocess.run")
    def test_worker_sends_only_selected_channels_without_images(self, run):
        def fake_cli(cmd, **kwargs):
            self.assertNotIn("--image", cmd)
            schema = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
            self.assertEqual(schema["properties"]["moves"]["maxItems"], 6)
            return CompletedProcess(cmd, 0, '{"moves":["tap 2"]}', f"model: {worker.MODEL}\n")

        run.side_effect = fake_cli
        for sensors, channels in (
            ("touch", {"touch_n"}),
            ("audio", {"audio_pct"}),
            ("both", {"touch_n", "audio_pct"}),
        ):
            with self.subTest(sensors=sensors):
                run.reset_mock()
                trial = self.trial(sensors)
                initial = observe(trial)
                trial.step("tap 2")
                after = observe(trial)
                after["layout"] = "excluded_layout_marker"
                history = [{"action": "tap 2", **measurements(after)}]
                self.assertEqual(set(history[0]), {"action"} | channels)
                requests = [{"op": "reset"}, *({"op": "act", "obs": o} for o in (initial, after))]
                stream = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
                with (
                    patch("sys.stdin", stream),
                    patch("sys.stdout", new_callable=io.StringIO) as out,
                ):
                    worker.main()
                replies = [json.loads(line) for line in out.getvalue().splitlines()]
                self.assertEqual(replies, [{"ok": True}, {"action": "tap 2"}, {"action": "tap 2"}])
                prompts = [call.kwargs["input"] for call in run.call_args_list]
                self.assertEqual(prompts, [instructions(initial, []), instructions(after, history)])
                self.assertIn(after["prompt"], prompts[-1])
                self.assertNotIn("excluded_layout_marker", prompts[-1])
                for field in channels:
                    self.assertIn(f'"{field}"', prompts[-1])
                for field in {"touch_n", "audio_pct"} - channels:
                    self.assertNotIn(f'"{field}"', prompts[-1])
