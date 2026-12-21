"""Union deck identity through the CLI, saved episodes and frozen action replays."""

import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from marble_maze.servo import ServoTrial

from reasoning_bench.cli import main
from reasoning_bench.replay import replay
from reasoning_bench.report import read_run
from tests.test_agent import call
from tools.check_marble_agent import audit
from tools.check_turnstile import start
from tools.refine_servo import rerun


class UnionDeckCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.actor = self.enterContext(
            patch("reasoning_bench.providers.resolve")
        ).return_value.decide
        self.actor.return_value = call("stop")
        self.enterContext(
            patch.object(ServoTrial, "image", return_value=np.zeros((8, 8, 3), np.uint8))
        )

    def cli(self, *args, status=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(list(map(str, args))), status, err.getvalue())
        return err.getvalue() if status else out.getvalue()

    def evaluate(self, folder, maze, *flags):
        return json.loads(
            self.cli(
                "run",
                "--task",
                "marble-maze",
                "--model",
                "codex/mock",
                "--interface",
                "servo",
                "--camera-only",
                "--maze",
                maze,
                "--out",
                folder,
                "--json",
                *flags,
            )
        )

    def test_roundtrip_and_legacy_absence(self):
        base = self.root / "base"
        enabled = self.root / "union"
        move = call(
            "servo", left_grip=1, right_grip=1, left_mrad=[0] * 5, right_mrad=[0] * 5, ticks=1
        )
        self.actor.side_effect = [move, call("stop")] * 4
        baseline = self.evaluate(base, "runoff", "--ball", "paired")
        result = self.evaluate(enabled, "runoff", "--ball", "paired", "--union-deck")
        plain, old, _ = read_run(base)
        meta, rows, cases = read_run(enabled)
        for record in (baseline, plain, *old):
            self.assertNotIn("union_deck", record)
        for record in (result, meta, *rows):
            self.assertIs(record["union_deck"], True)
        self.assertNotEqual(old[0]["scene_sha256"], rows[0]["scene_sha256"])
        self.assertEqual(len(replay(base)), 2)
        self.assertEqual(len(replay(enabled)), 2)
        self.assertIn("union deck", self.cli("report", enabled))
        self.assertEqual(audit(enabled)["calls"], 4)
        self.assertEqual(rerun(meta, cases[0], rows[0], rows[0]["actions"], 2)["steps"], 1)
        for value in (False, 1, None):
            (enabled / "run.json").write_text(json.dumps({**meta, "union_deck": value}))
            with self.assertRaises(ValueError):
                read_run(enabled)
        (enabled / "run.json").write_text(json.dumps(meta))
        rows[0].pop("union_deck")
        (enabled / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaises(ValueError):
            read_run(enabled)

    def test_gate_comparison_and_support(self):
        for maze in ("turnstile", "escapement"):
            target = self.root / maze
            comparison = self.evaluate(
                target,
                maze,
                "--union-deck",
                "--robots",
                "so101",
                "--wrist-sensors",
                "--support",
                "contact",
            )
            self.assertIs(comparison["union_deck"], True)
            self.assertIs(comparison["robots"]["so101"]["union_deck"], True)
            meta, rows, cases = read_run(target / "so101")
            with ExitStack() as stack:
                trial, _ = start(stack, meta, cases[0], rows[0])
                self.assertIsNotNone(trial.union_deck)
            self.assertEqual(len(replay(target / "so101")), 2)

    def test_incompatible_conditions_rejected_before_provider(self):
        for task, maze, extra in (
            ("linked-mazes", "classic", []),
            ("spring-latch", "classic", []),
            ("marble-maze", "classic", ["--track", "servo"]),
            ("marble-maze", "precision", ["--track", "servo"]),
            ("marble-maze", "runoff", ["--track", "continuous"]),
            ("marble-maze", "runoff", ["--track", "servo", "--robot", "carriage"]),
            (
                "marble-maze",
                "escapement",
                ["--track", "servo", "--camera", "perspective", "--start-at-gate"],
            ),
        ):
            with self.subTest(task=task, maze=maze, flags=extra):
                self.cli(
                    "run",
                    "--task",
                    task,
                    "--model",
                    "codex/mock",
                    "--maze",
                    maze,
                    "--camera-only",
                    "--union-deck",
                    "--out",
                    self.root,
                    *extra,
                    status=2,
                )
                self.assertFalse(list(self.root.iterdir()))
        self.actor.assert_not_called()
