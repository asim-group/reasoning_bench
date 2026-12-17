"""Exercise layout selection, replay and score identity across Marble Maze suites."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from reasoning_bench.cli import main


def pickup(obs):
    return "stop" if obs["step"] else [1, 1, -1, -1, 0]


class PrecisionCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, expected=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            status = main(list(map(str, args)))
        self.assertEqual(status, expected, err.getvalue())
        return out.getvalue()

    def evaluate(self, folder, *flags):
        return json.loads(
            self.cli(
                "run",
                "--task",
                "marble-maze",
                "--policy",
                f"{__name__}:pickup",
                "--out",
                folder,
                "--json",
                *flags,
            )
        )

    def test_precision_suite_identity_and_replay(self):
        self.assertIn("--maze precision", self.cli("describe", "marble-maze"))
        folder = self.root / "precision"
        result = self.evaluate(folder, "--maze", "precision", "--robot", "carriage")
        self.assertEqual(result["maze"], "precision")
        self.assertEqual(result["episodes"], 2)
        self.assertIn("maze precision", self.cli("report", folder))
        self.assertEqual(json.loads(self.cli("report", folder, "--json")), result)
        self.cli("replay", folder)
        manifest = folder / "run.json"
        data = json.loads(manifest.read_text())
        self.assertEqual(set(data["case_ids"]), {"mp-0000-A", "mp-0000-B"})
        self.assertEqual(data["maze"], "precision")
        log = folder / "episodes.jsonl"
        original = log.read_text()
        self.assertEqual({json.loads(s)["maze"] for s in original.splitlines()}, {"precision"})
        log.write_text(original.replace('"precision"', '"classic"', 1))
        self.cli("report", folder, expected=2)
        log.write_text(original)
        for value in ("classic", "unknown", None):
            manifest.write_text(json.dumps({**data, "maze": value}))
            self.cli("report", folder, expected=2)
        del data["maze"]
        manifest.write_text(json.dumps(data))
        self.cli("replay", folder, expected=2)

    def test_legacy_classic_run_replays_without_layout_field(self):
        folder = self.root / "classic"
        result = self.evaluate(folder, "--robot", "carriage")
        self.assertEqual(result["maze"], "classic")
        data = json.loads((folder / "run.json").read_text())
        self.assertEqual(data["case_ids"], ["mm-0000-A", "mm-0000-B"])
        for name in ("run.json", "summary.json", "episodes.jsonl"):
            path = folder / name
            records = (
                [json.loads(line) for line in path.read_text().splitlines()]
                if name.endswith(".jsonl")
                else [json.loads(path.read_text())]
            )
            if name == "run.json":
                records[0]["version"] = "0.5.0"
            for record in records:
                del record["maze"]
                record["sensors"] = "none"
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
        self.cli("replay", folder)

    def test_custom_comparison(self):
        folder = self.root / "compare"
        result = self.evaluate(
            folder, "--maze", "precision", "--seeds", 7, "--robots", "carriage", "taku"
        )
        self.assertEqual(result["maze"], "precision")
        self.assertEqual(result["split"], "custom")
        for robot, summary in result["robots"].items():
            self.assertEqual(summary["maze"], "precision")
            self.cli("replay", folder / robot, "--case", "mp-0007-A")

    def test_precision_requires_marble_maze(self):
        folder = self.root / "linked-mazes"
        self.cli(
            "run",
            "--task",
            "linked-mazes",
            "--policy",
            "oracle",
            "--maze",
            "precision",
            "--out",
            folder,
            expected=2,
        )
        self.assertFalse(folder.exists())
