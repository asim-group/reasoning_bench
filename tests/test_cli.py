"""Headless end-to-end checks for the CLI, policy boundary and physical replay."""

import io
import json
import shlex
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from reasoning_bench.cli import main


def invalid(obs):
    return "UD" if obs["track"] == "discrete" else [0.0, float("nan"), 0.0]


def rows(folder):
    return [json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()]


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, expected=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            status = main(list(map(str, args)))
        self.assertEqual(status, expected, err.getvalue())
        return out.getvalue()

    def test_custom_prompt_and_worker_parity(self):
        prompt = self.root / "goal.txt"
        prompt.write_text("Test the left boundary.\nThen stop.\n", encoding="utf-8")
        policy = self.root / "probe.py"
        policy.write_text(
            """import json, sys
def act(obs):
    with open(__file__ + ".log", "a", encoding="utf-8") as log:
        print(json.dumps(obs), file=log)
    return "<" if obs["step"] == 0 else "stop"

if __name__ == "__main__":
    for line in sys.stdin:
        req = json.loads(line)
        reply = {"ok": True} if req["op"] == "reset" else {"action": act(req["obs"])}
        print(json.dumps(reply), flush=True)
"""
        )
        command = "exec:" + shlex.join([sys.executable, "-u", str(policy)])
        for i, spec in enumerate((f"{policy}:act", command)):
            folder = self.root / str(i)
            self.cli("run", "--policy", spec, "--prompt-file", prompt, "--out", folder)
            config = json.loads((folder / "run.json").read_text())
            self.assertFalse(config["canonical_prompt"])
            self.assertFalse(config["privileged"])
            config["prompt"] = "Changed after the run."
            (folder / "run.json").write_text(json.dumps(config))
            self.cli("report", folder, expected=2)
        self.assertEqual(rows(self.root / "0"), rows(self.root / "1"))
        observations = [
            json.loads(s) for s in policy.with_suffix(".py.log").read_text().splitlines()
        ]
        self.assertEqual(len(observations), 8)
        self.assertEqual(observations[:4], observations[4:])
        self.assertEqual(observations[:2], observations[2:4])
        common = {"task", "track", "prompt", "instructions", "step", "remaining", "proprio"}
        for i, obs in enumerate(observations):
            self.assertEqual(set(obs), common | {"state", "moved"})
            self.assertEqual(obs["prompt"], prompt.read_text())
            self.assertEqual(obs["step"], i % 2)
            self.assertIs(obs["moved"], False if i % 2 else None)

    def test_invalid_actions_are_scored_without_applying_them(self):
        for track in ("discrete", "continuous"):
            with self.subTest(track=track):
                folder = self.root / track
                output = self.cli(
                    "run",
                    "--track",
                    track,
                    "--policy",
                    f"{__name__}:invalid",
                    "--out",
                    folder,
                    "--json",
                    expected=1,
                )
                self.assertEqual(json.loads(output)["outcomes"], {"invalid_action": 2})
                self.assertEqual([r["actions"] for r in rows(folder)], [[], []])
                self.cli("replay", folder)

    def test_both_variants_required_and_replay_checks_actions(self):
        folder = self.root / "oracle"
        summary = json.loads(self.cli("run", "--policy", "oracle", "--out", folder, "--json"))
        self.assertEqual(
            (summary["successes"], summary["pairs_solved"], summary["score"]), (2, 1, 100)
        )
        self.assertEqual(json.loads(self.cli("report", folder, "--json")), summary)
        self.cli("replay", folder)
        # A fixed recording solves its source maze but cannot solve the paired variant.
        original = rows(folder)
        policy = self.root / "fixed.py"
        policy.write_text(
            f"actions = {original[0]['actions']!r} + ['stop']\n"
            "def act(obs): return actions[obs['step']]\n"
        )
        result = json.loads(
            self.cli("run", "--policy", f"{policy}:act", "--out", self.root / "fixed", "--json")
        )
        self.assertEqual((result["successes"], result["pairs_solved"], result["score"]), (1, 0, 0))
        original[0]["actions"][0] = "<"
        (folder / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in original))
        self.cli("replay", folder, expected=2)

    def test_incomplete_or_duplicate_cases_cannot_be_scored(self):
        folder = self.root / "run"
        self.cli("run", "--policy", "oracle", "--seeds", "0", "0", "--out", folder, expected=2)
        self.cli("run", "--policy", f"{__name__}:invalid", "--out", folder, expected=1)
        path = folder / "episodes.jsonl"
        first = path.read_text().splitlines()[0] + "\n"
        for data in (first, first * 2):
            path.write_text(data)
            self.cli("report", folder, expected=2)
            self.cli("replay", folder, expected=2)
