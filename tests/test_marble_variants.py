"""Public CLI, solver and replay boundaries for paired cameras and passive gates."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from marble_maze.layout import GOAL, _edge, cases, solve
from marble_maze.servo import ServoTrial

from reasoning_bench.protocol import MARBLE
from reasoning_bench.replay import replay
from reasoning_bench.report import read_run
from reasoning_bench.runner import run
from tests.test_agent import call
from tools.check_marble_agent import audit, check_measurements

RGB = np.full((32, 32, 3), 17, dtype=np.uint8)


class Variants(unittest.TestCase):
    def config(self, out, **kw):
        return dict(
            task=MARBLE,
            policy="agent",
            model="codex/test",
            camera_only=True,
            camera="perspective",
            seeds=(0,),
            progress=False,
            out=out,
            **kw,
        )

    def test_gate_cannot_be_bypassed_on_any_published_route(self):
        for split in ("smoke", "dev", "test"):
            by_seed = {}
            for case in cases(split, maze="turnstile"):
                board = case.layout
                self.assertIn(board.gate, (-1, 1))
                by_seed.setdefault(case.seed, []).append(board)
                entrance = _edge(solve(board)[-2], GOAL)
                with self.assertRaisesRegex(ValueError, "no route"):
                    solve(replace(board, edges=board.edges - {entrance}))
            for a, b in by_seed.values():
                self.assertEqual(a, replace(b, gate=-b.gate))

    def test_gate_identity_hidden_from_agent(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ServoTrial, "image", return_value=RGB),
            patch("reasoning_bench.providers.resolve") as resolve,
        ):
            root = Path(tmp)
            settings = self.config(root, maze="turnstile")
            resolve.return_value.decide.return_value = call("stop")
            with self.assertRaisesRegex(ValueError, "servo"):
                run(track="continuous", **settings)
            with self.assertRaisesRegex(ValueError, "runoff"):
                run(track="servo", ball="paired", **settings)
            run(track="servo", **settings)
            a, b = [
                json.loads(c.kwargs["prompt"]) for c in resolve.return_value.decide.call_args_list
            ]
            self.assertEqual(a, b)
            check_measurements(a)
            meta, rows, _ = read_run(root)
            self.assertIn("spring-loaded", meta["prompt"])
            self.assertNotEqual(rows[0]["scene_sha256"], rows[1]["scene_sha256"])
            self.assertEqual(audit(root)["calls"], 2)
            self.assertEqual(len(replay(root)), 2)

    def test_cycles_is_used_by_the_agent_and_logged(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("marble_maze.cycles.CyclesCamera") as render,
            patch("reasoning_bench.providers.resolve") as resolve,
        ):
            root = Path(tmp)
            settings = self.config(
                root, maze="runoff", ball="paired", renderer="cycles", track="servo"
            )
            render.return_value.image.return_value = RGB
            resolve.return_value.decide.return_value = call("stop")
            for override in (
                {"occlusion": "simple"},
                {"camera": None},
                {"lighting": "panel"},
                {"maze": "turnstile", "ball": None},
            ):
                with self.assertRaisesRegex(ValueError, "renderer"):
                    run(**(settings | override))
            result = run(**settings)
            self.assertEqual(result["renderer"], "cycles")
            self.assertEqual(render.return_value.image.call_count, 2)
            self.assertEqual(render.return_value.close.call_count, 2)
            prompt = json.loads(resolve.return_value.decide.call_args.kwargs["prompt"])
            self.assertEqual(prompt["measurements"]["renderer"], "cycles")
            self.assertEqual(audit(root)["calls"], 2)
            self.assertEqual(len(replay(root)), 2)
            manifest = root / "run.json"
            meta = json.loads(manifest.read_bytes())
            del meta["renderer"]
            manifest.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                read_run(root)
