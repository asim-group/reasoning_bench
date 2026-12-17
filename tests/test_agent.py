"""End-to-end agent loop on MuJoCo using offline model responses."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reasoning_bench.cli import main
from reasoning_bench.providers import ToolResponseError


def call(name, **args):
    return {
        "model": "mock",
        "usage": {"input_tokens": 11, "output_tokens": 5},
        "name": name,
        "arguments": args,
    }


def trace(root):
    return [json.loads(row) for row in (root / "decisions.jsonl").read_text().splitlines()]


class AgentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, {"OPENROUTER_API_KEY": "fake-key-for-local-test"})
        env.start()
        self.addCleanup(env.stop)
        deny = patch(
            "reasoning_bench.providers._post", side_effect=AssertionError("unexpected network")
        )
        deny.start()
        self.addCleanup(deny.stop)

    def cli(self, *args, status=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(list(map(str, args))), status, err.getvalue())
        return out.getvalue() if not status else err.getvalue()

    def evaluate(self, task, *flags, status=0):
        return self.cli(
            "run",
            "--model",
            "openrouter/test/agent",
            "--task",
            task,
            "--out",
            self.root,
            "--json",
            *flags,
            status=status,
        )

    def test_move_call_uses_next_observation_and_resets_history(self):
        decisions = [call("move", direction="left_down"), call("stop")] * 2
        with patch("reasoning_bench.providers.Client.decide", side_effect=decisions) as api:
            result = json.loads(self.evaluate("linked-mazes", "--images", "never"))
        self.assertEqual(result["mean_actions"], 1)
        self.assertFalse(result["privileged"] or result["rgb"])
        for i, post in enumerate(api.call_args_list):
            state = json.loads(post.kwargs["prompt"])
            self.assertEqual(len(state["previous"]), i % 2)
            self.assertEqual(post.kwargs["images"], [])
            self.assertNotIn("lm-0000", post.kwargs["prompt"])
            if i % 2:
                self.assertEqual(
                    state["previous"][0]["result"]["state"], state["measurements"]["state"]
                )
                self.assertIsInstance(state["measurements"]["moved"], bool)
        self.assertIn("4 calls", self.cli("transcript", self.root))
        self.assertIn("2 calls", self.cli("transcript", self.root, "--case", "lm-0000-A"))
        self.assertIn("Verified 2", self.cli("replay", self.root))
        self.assertEqual(result, json.loads(self.cli("report", self.root, "--json")))
        for file in self.root.iterdir():
            if file.is_file():
                self.assertNotIn(b"fake-key-for-local-test", file.read_bytes())

    def test_camera_only_no_motion_when_looking_or_rejected(self):
        replies = [
            call("look"),
            call("probe", cube=4, distance_mm=80),
            call("probe", cube=0, distance_mm=80),
            call("look"),
            call("stop"),
        ] * 2
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with (
            patch("balance.control.BalanceTrial.image", return_value=image),
            patch("reasoning_bench.providers.Client.decide", side_effect=replies) as api,
        ):
            result = json.loads(
                self.evaluate("balance", "--camera-only", "--images", "on-demand", "--save-frames")
            )
        self.assertEqual(result["mean_probes"], 1)
        log = trace(self.root)
        self.assertEqual(
            [x["status"] for x in log[:6]],
            ["camera", "rejected", "motion", "camera", "stop", "end"],
        )
        self.assertEqual([x["step"] for x in log[:5]], [0, 0, 0, 1, 1])
        for i, post in enumerate(api.call_args_list):
            self.assertEqual(len(post.kwargs["images"]), [0, 1, 1, 1, 2][i % 5])
            state = json.loads(post.kwargs["prompt"])
            self.assertEqual(state["current_image"], i % 5 not in (0, 3))
            self.assertNotIn("needle_deg", post.kwargs["prompt"])
            self.assertNotIn("trim_x", post.kwargs["prompt"])
            if i % 5 == 2:
                self.assertIn("rejected", state)
        image_file = next((self.root / "frames").glob("*.png"))
        self.assertEqual(
            hashlib.sha256(image_file.read_bytes()).hexdigest(), log[2]["image_sha256"][0]
        )

    def test_tilt_motion_consumes_ticks_without_inference_and_honours_limit(self):
        for task in ("marble-maze", "four-marbles"):
            with self.subTest(task=task):
                self.root = self.root / task
                responses = [call("pick_up"), call("tilt", roll_deg=0, pitch_deg=1, ticks=5)] * 2
                with patch("reasoning_bench.providers.Client.decide", side_effect=responses) as api:
                    summary = json.loads(
                        self.evaluate(task, "--max-calls", "2", "--images", "never")
                    )
                self.assertEqual(api.call_count, 4)
                self.assertEqual(summary["mean_actions"], 31)
                rows = trace(self.root)
                self.assertEqual(rows[1]["executed"], 5)
                self.assertAlmostEqual(rows[1]["sim_seconds"], 0.25)
                self.assertEqual(rows[2]["reason"], "call_limit")
                self.assertTrue(rows[0]["after"]["grasped"])
                self.cli("replay", self.root)

    def test_multiple_models_same_cases_and_no_credentials_needed_for_replay(self):
        with patch("reasoning_bench.providers.Client.decide", return_value=call("stop")):
            comparison = json.loads(
                self.cli(
                    "run",
                    "--models",
                    "openrouter/company/a",
                    "openrouter/company/b",
                    "--out",
                    self.root,
                    "--images",
                    "never",
                    "--json",
                )
            )
        self.assertEqual(
            list(comparison["models"]), ["openrouter/company/a", "openrouter/company/b"]
        )
        a, b = [self.root / f"model-0{i}" for i in (1, 2)]
        self.assertEqual(
            json.loads((a / "run.json").read_text())["case_ids"],
            json.loads((b / "run.json").read_text())["case_ids"],
        )
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}):
            self.cli("replay", a)
            self.cli("transcript", b)

    def test_invalid_responses_are_bounded_and_do_not_move(self):
        with patch(
            "reasoning_bench.providers.Client.decide", side_effect=ToolResponseError("bad reply")
        ) as api:
            result = json.loads(self.evaluate("linked-mazes", "--images", "never"))
        self.assertEqual(result["mean_actions"], 0)
        self.assertEqual(api.call_count, 6)
        self.assertEqual(trace(self.root)[-1]["reason"], "rejected_calls")

    def test_transport_failure_is_not_a_score(self):
        with patch("reasoning_bench.providers.Client.decide", side_effect=ValueError("HTTP 429")):
            msg = self.evaluate("linked-mazes", "--images", "never", status=2)
        self.assertIn("429", msg)
        self.assertEqual(trace(self.root)[0]["status"], "provider_error")
        self.assertFalse((self.root / "summary.json").exists())

    def test_reject_ambiguous_or_incomplete_options_before_inference(self):
        for flags in (
            ("--camera-only", "--images", "never"),
            ("--max-calls", "0"),
            ("--policy", "oracle"),
            ("--base-url", "https://example.com"),
        ):
            self.evaluate("balance", *flags, status=2)
        self.cli("run", "--policy", "agent", status=2)
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}):
            self.assertIn("OPENROUTER_API_KEY", self.evaluate("balance", status=2))

    def test_live_wait_keeps_ui_responsive(self):
        from threading import Event
        from unittest.mock import Mock

        from reasoning_bench.agent import _request

        ready = Event()
        client = Mock()
        client.decide.side_effect = lambda: ready.wait(2)
        self.assertTrue(_request(client, ready.set))
