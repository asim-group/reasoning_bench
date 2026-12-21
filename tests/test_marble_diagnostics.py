"""Regression cases for frozen motor and non-identical camera replays."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from marble_maze.cycles import CyclesCamera

from reasoning_bench.policies import PolicyError
from reasoning_bench.protocol import MARBLE
from reasoning_bench.runner import run
from tests.test_agent import call
from tools.check_marble_agent import audit
from tools.compare_cycles_agent import compare
from tools.refine_servo import audit as refine


class DiagnosticTests(unittest.TestCase):
    def test_archive_and_new_renderer_cannot_be_confused(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        altered = image.copy()
        altered[5, 3, 1] = 1
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(CyclesCamera, "image", return_value=image),
            patch("reasoning_bench.providers.resolve") as resolve,
        ):
            root = Path(tmp)
            reply = call(
                "servo", left_grip=1, right_grip=1, left_mrad=[0] * 5, right_mrad=[0] * 5, ticks=1
            )
            resolve.return_value.decide.side_effect = [reply, call("stop")] * 2
            run(
                task=MARBLE,
                policy="agent",
                model="codex/test",
                camera_only=True,
                renderer="cycles",
                camera="perspective",
                maze="runoff",
                track="servo",
                ball="paired",
                save_frames=True,
                progress=False,
                out=root,
            )
            with patch.object(CyclesCamera, "image", return_value=altered):
                with self.assertRaisesRegex(PolicyError, "rendered PNG"):
                    audit(root)
                diagnostic = compare(root)
                self.assertFalse(diagnostic["fresh_pixels_exact"])
                self.assertEqual(len(diagnostic["comparisons"]), 4)
                for frame in diagnostic["comparisons"]:
                    self.assertEqual((frame["pixels_changed"], frame["max_channel_error"]), (1, 1))
                path = next((root / "frames").glob("*.png"))
                path.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Invalid archived PNG"):
                    compare(root)
            output = refine(root)
            self.assertEqual(len(output["trials"]), 4)
            for row in output["trials"]:
                self.assertEqual(set(row["step_us"]), {"500", "1000"})
                for metrics in row["step_us"].values():
                    self.assertEqual(metrics["time_s"], 0.05)
