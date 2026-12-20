"""Verify that the lighting option reaches the agent and preserves old runs."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from marble_maze.control import MarbleTrial
from marble_maze.optics import panel

from reasoning_bench.protocol import MARBLE
from reasoning_bench.replay import replay
from reasoning_bench.report import read_run
from reasoning_bench.runner import run
from tools.check_marble_agent import audit


class PanelTests(unittest.TestCase):
    def test_light_is_restored_even_on_interrupted_readback(self):
        light = SimpleNamespace(
            pos=np.array([-0.10, -0.072, 0.82]),
            dir=np.array([0.125, 0.09, -1.0]),
            castshadow=True,
        )
        scene = SimpleNamespace(lights=[light], nlight=1)
        position, direction = light.pos.copy(), light.dir.copy()
        samples = []

        def capture():
            samples.append(tuple(light.dir))
            return np.full((2, 4, 3), 255 if len(samples) <= 8 else 1, dtype=np.uint8)

        renderer = SimpleNamespace(scene=scene, height=2, width=4, render=capture)
        np.testing.assert_array_equal(panel(renderer), np.full((2, 4, 3), 128))
        self.assertEqual(len(set(samples)), 16)
        renderer.render = lambda: 1 / 0
        with self.assertRaises(ZeroDivisionError):
            panel(renderer)
        np.testing.assert_array_equal(position, light.pos)
        np.testing.assert_array_equal(direction, light.dir)

    def test_only_available_for_visual_marble(self):
        for task, camera, lighting in (
            ("balance", True, "panel"),
            (MARBLE, False, "panel"),
            (MARBLE, True, "unknown"),
        ):
            with self.assertRaisesRegex(ValueError, "lighting"):
                run(
                    out=None,
                    task=task,
                    policy="agent",
                    model="codex/unused",
                    camera_only=camera,
                    lighting=lighting,
                )

    def test_episode_and_summary_record_the_condition(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(MarbleTrial, "image", lambda t: np.zeros((3, 5, 3), dtype=np.uint8)),
            patch(
                "lab.agents.ask", return_value=({"call": {"name": "stop", "arguments": {}}}, "test")
            ),
        ):
            root = Path(tmp)
            summary = run(
                out=root,
                task=MARBLE,
                camera_only=True,
                lighting="panel",
                model="codex/test",
                policy="agent",
                progress=False,
            )
            meta, rows, _ = read_run(root)
            for record in [summary, meta, *rows]:
                self.assertEqual(record["lighting"], "panel")
            self.assertEqual(len(replay(root)), 2)
            self.assertEqual(audit(root)["calls"], 2)
            del meta["lighting"]
            (root / "run.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Inconsistent episode"):
                read_run(root)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_reconstruct_model_exposures_with_panel(self):
        def call(name):
            return {"call": {"name": name, "arguments": {}}}, "test"

        with (
            TemporaryDirectory() as tmp,
            patch("lab.agents.ask", side_effect=[call("pick_up"), call("stop")] * 2) as api,
        ):
            run(
                out=tmp,
                task=MARBLE,
                maze="precision",
                occlusion="hard",
                camera_only=True,
                lighting="panel",
                model="codex/test",
                policy="agent",
                save_frames=True,
                progress=False,
            )
            report = audit(tmp)
            self.assertEqual(api.call_count, 4)
            self.assertEqual(list(report["exposures"].values()), [4, 4])
            self.assertEqual(api.call_args_list[1].args[4], api.call_args_list[3].args[4])
