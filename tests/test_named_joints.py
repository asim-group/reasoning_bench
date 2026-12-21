"""Verify the mapping between a model's named fields and actual motor commands."""

import io
import json
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from lab import named_joints as named
from lab.bayonet import build
from lab.cli import _summary, _verify
from lab.core import Trial
from lab.experiment import decision_request, run, validate_reply

from examples.bayonet import sequence
from reasoning_bench.cli import main


def command(action):
    names = [f"panda_joint{i}" for i in range(1, 8)] + ["opening_mm", "duration_ms"]
    return dict(reversed(list(zip(names, action, strict=True))))


class NamedJointTests(unittest.TestCase):
    def test_lossless_by_name_and_same_limits(self):
        with closing(Trial(build(32, 3))) as t:
            action = sequence(-49)[0]
            row = command(action)
            spec = named.schema(t)["properties"]["joints"]["items"]
            self.assertFalse(spec["additionalProperties"])
            self.assertEqual(set(spec["required"]), row.keys())
            reply = {"joints": [row]}
            self.assertEqual(named.vectors(t, reply), {"skills": [], "joints": [action]})
            self.assertEqual(named.encode(t, action), row)
            for bad in (
                {"joints": [action]},
                {},
                {"joints": [{"duration_ms": 100}]},
                {"joints": [{**row, "skill": "pick"}]},
                {**reply, "skills": []},
            ):
                self.assertIsNone(named.vectors(t, bad))
            for k, v in (
                ("panda_joint7", 24),
                ("opening_mm", 600.9),
                ("duration_ms", 99),
                ("panda_joint1", float("inf")),
                ("panda_joint2", True),
            ):
                batch = named.vectors(t, {"joints": [row, {**row, k: v}]})
                self.assertIsNone(validate_reply(t, "servo", batch))

    def test_schema_does_not_add_kinematic_help(self):
        with closing(Trial(build(128, 3))) as t:
            with patch.object(t.arm, "solve", side_effect=AssertionError):
                _, before, _ = decision_request(t, [], "servo", [], camera_only=True)
                role, after, schema = decision_request(
                    t, [], "servo", [], camera_only=True, named_joints=True
                )
            first, second = json.loads(before), json.loads(after)
            first.pop("mode")
            second.pop("mode")
            self.assertEqual(first, second)
            self.assertNotIn("waypoint_library", second)
            self.assertNotIn("measurements", second["observation"])
            self.assertEqual(schema["required"], ["joints"])
            self.assertIn("duration_ms", role)

    @patch("lab.experiment.picture", return_value=b"frame")
    @patch("lab.agents.ask")
    def test_cli_batch_replays_from_raw_replies(self, ask, _picture):
        path = sequence(-49)
        ask.side_effect = [
            ({"joints": [command(a) for a in batch]}, "fake") for batch in (path[:4], path[4:])
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            f = Path(tmp) / "trial"
            args = [
                "run",
                "--task",
                "bayonet",
                "--camera-only",
                "--model",
                "codex/test",
                "--named-joints",
                "--seeds",
                "32",
                "--level",
                "3",
                "--out",
                str(f),
            ]
            self.assertEqual(main(args), 0)
            calls = ask.call_args_list
            follow = json.loads(calls[1].args[2])
            self.assertEqual(follow["history"][3]["action"], command(path[3]))
            episode = f / "bayonet-0032" / "episode.json"
            row = json.loads(episode.read_text())
            self.assertTrue(row["success"])
            self.assertEqual([a["action"] for a in row["trajectory"]], path)
            self.assertEqual([c["action_index"] for c in row["calls"]], [0, 4])
            for name in ("summary", "run"):
                self.assertTrue(json.loads((f / f"{name}.json").read_text())["named_joints"])
            self.assertEqual(main(["replay", str(f)]), 0)
            self.assertEqual(ask.call_count, 2)
            row["calls"][0]["response"]["joints"][0]["duration_ms"] += 50
            episode.write_text(json.dumps(row))
            self.assertEqual(main(["replay", str(f)]), 2)

    @patch("lab.experiment.picture", return_value=b"frame")
    @patch("lab.agents.ask")
    def test_invalid_is_never_repaired_and_cannot_be_relabelled(self, ask, _picture):
        a = command(sequence(45)[0])
        ask.return_value = ({"joints": [a, {**a, "panda_joint7": 24}]}, "fake")
        row = run(
            "bayonet", 0, 3, interface="servo", model="fake", camera_only=True, named_joints=True
        )
        self.assertEqual(row["reason"], "invalid_action")
        self.assertEqual(row["trajectory"], [])
        _verify("bayonet-0000", row, None)
        changed = deepcopy(row)
        changed["calls"][0]["response"] = {"joints": []}
        with self.assertRaisesRegex(ValueError, "reason"):
            _verify("bayonet-0000", changed, None)
        row["calls"][0]["action_index"] = 1
        with self.assertRaisesRegex(ValueError, "misplaced"):
            _verify("bayonet-0000", row, None)

    def test_summary_separates_input_formats(self):
        with self.assertRaisesRegex(ValueError, "separately"):
            _summary([{"named_joints": True}, {}])
        with redirect_stderr(io.StringIO()):
            for task, opts in (
                ("twin-pin", ["--policy", "reference"]),
                ("marble-maze", ["--model", "codex/test"]),
                ("twin-pin", ["--interface", "joints", "--model", "codex/test"]),
            ):
                self.assertEqual(main(["run", "--task", task, "--named-joints", *opts]), 2)
