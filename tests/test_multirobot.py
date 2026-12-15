"""Check that comparisons produce separate, independently replayable evaluations."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import ClassVar

from reasoning_bench.cli import main
from reasoning_bench.presets import PRESETS


class OneStep:
    closed: ClassVar[list[int]] = []

    def __init__(self):
        self.episodes = 0

    def reset(self):
        self.episodes += 1

    def act(self, obs):
        if obs["step"]:
            return "stop"
        return {
            "linked-mazes": "U",
            "blind-keys": "tap 0",
            "marble-maze": [1, 1, -1, -1, 0],
        }[obs["task"]]

    def close(self):
        self.closed.append(self.episodes)


def invalid_on_arm(obs):
    return "invalid" if "robot" in obs else "stop"


class MultiRobotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, status=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            result = main(list(map(str, args)))
        self.assertEqual(result, status, err.getvalue())
        return out.getvalue()

    def test_same_cases_fresh_policy_and_individual_scores(self):
        robots = [*PRESETS, "carriage"]
        for task, metric in (
            ("linked-mazes", "blocked_actions"),
            ("blind-keys", "mean_probes"),
            ("marble-maze", "contact_steps"),
        ):
            with self.subTest(task=task):
                out = self.root / task
                OneStep.closed.clear()
                text = self.cli(
                    "run",
                    "--task",
                    task,
                    "--robots",
                    *robots,
                    "--seeds",
                    7,
                    "--policy",
                    f"{__name__}:OneStep",
                    "--prompt",
                    "Try one action.",
                    "--out",
                    out,
                    "--json",
                )
                self.assertEqual(OneStep.closed, [2] * len(robots))
                comparison = json.loads((out / "comparison.json").read_text())
                self.assertEqual(json.loads(text), comparison)
                self.assertNotIn("score", comparison)
                self.assertEqual(list(comparison["robots"]), robots)
                hashes, suites = set(), set()
                for robot, row in comparison["robots"].items():
                    folder = out / robot
                    manifest = json.loads((folder / "run.json").read_text())
                    suites.add(tuple(manifest["case_ids"]))
                    self.assertEqual(manifest["seeds"], [7])
                    self.assertEqual(manifest["prompt"], "Try one action.")
                    self.assertEqual(row["prompt_sha256"], comparison["prompt_sha256"])
                    hashes.add(row["robot_sha256"])
                    arms = 2 if task == "marble-maze" else 1
                    self.assertEqual(row["arm_count"], arms if robot in PRESETS else 0)
                    self.assertEqual(row["joints_per_arm"], 7 if robot in PRESETS else 0)
                    self.assertIn(metric, row)
                    report = json.loads(self.cli("report", folder, "--json"))
                    self.assertEqual({key: row[key] for key in report}, report)
                    self.cli("replay", folder)
                self.assertEqual(len(hashes), len(robots))
                self.assertEqual(len(suites), 1)

    def test_invalid_action_keeps_other_robot_result(self):
        text = self.cli(
            "run",
            "--robots",
            "g1",
            "carriage",
            "--policy",
            f"{__name__}:invalid_on_arm",
            "--out",
            self.root,
            status=1,
        )
        self.assertIn("Pairs solved", text)
        rows = json.loads((self.root / "comparison.json").read_text())["robots"]
        self.assertEqual(rows["g1"]["outcomes"], {"invalid_action": 2})
        self.assertEqual(rows["carriage"]["outcomes"], {"stopped": 2})

    def test_reject_conflicts_duplicates_and_existing_files(self):
        args = ("run", "--out", self.root, "--policy", "oracle", "--robots", "g1", "taku")
        for flags in (
            ("g1",),
            ("--robot", "g1"),
            ("--urdf", "missing.urdf"),
            ("--base-link", "base"),
            ("--ee-link", "tip"),
            ("--home=0",),
        ):
            with self.subTest(flags=flags):
                self.cli(*args, *flags, status=2)
                self.assertFalse(any(self.root.iterdir()))
        path = self.root / "comparison.json"
        path.write_text("existing")
        self.cli(*args, status=2)
        self.assertEqual(list(self.root.iterdir()), [path])
        self.assertEqual(path.read_text(), "existing")

    def test_joint_counts_in_help(self):
        listing = self.cli("robots")
        self.assertIn("2 x 7 joints", listing)
        for robot in PRESETS:
            self.assertIn(robot, listing)
            self.assertIn(f"{robot} (2 x 7 joints)", self.cli("describe", "marble-maze"))
            self.assertIn(f"{robot} (7 joints)", self.cli("describe", "blind-keys"))
