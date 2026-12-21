"""Exercise the Ledge CLI down to the two Blender camera requests."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lab.experiment import run
from PIL import Image

from reasoning_bench.cli import main


class BayonetOpticsTests(unittest.TestCase):
    def test_molded_finish_requires_a_bayonet_handle(self):
        with self.assertRaisesRegex(ValueError, "Molded hardware"):
            run("reversing-rail", 128, 3, renderer="cycles-molded")

    def test_guide_views_require_the_ledge_and_share_its_hardware(self):
        for mode, marker in (
            ("cycles-machined", "bayonet-machined-v1"),
            ("cycles-molded", "bayonet-molded-v1"),
            ("cycles-lens", "bayonet-molded-v1"),
        ):
            with self.subTest(mode=mode):
                self.check_view(mode, marker)

    def check_view(self, mode, marker):
        views = []

        def blender(cmd, **kwargs):
            scene = json.loads(Path(cmd[cmd.index("--") + 1]).read_text())
            self.assertEqual(scene["hardware"], marker)
            self.assertNotIn("lighting", scene)
            if mode == "cycles-lens":
                self.assertEqual(scene["lens"], "bayonet-lens-v1")
            else:
                self.assertNotIn("lens", scene)
            views.append(cmd[cmd.index("--view") + 1])
            Image.new("RGB", (512, 512)).save(cmd[cmd.index("--out") + 1])
            return CompletedProcess(cmd, 0)

        with (
            TemporaryDirectory() as tmp,
            patch("lab.cameras.shutil.which", return_value="blender"),
            patch("lab.cameras.subprocess.run", side_effect=blender),
            patch("lab.agents.ask", return_value=({"skills": [], "joints": []}, "test")) as ask,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as errors,
        ):
            args = [
                "run",
                "--task",
                "bayonet",
                "--renderer",
                mode,
                "--level",
                "3",
                "--interface",
                "servo",
                "--camera-only",
                "--model",
                "codex/test",
            ]
            self.assertEqual(main([*args, "--seeds", "127", "--out", tmp]), 2)
            self.assertRegex(errors.getvalue(), "128|[Ll]edge")
            self.assertEqual(views, [])
            ask.assert_not_called()
            self.assertEqual(main([*args, "--seeds", "128", "--out", tmp]), 0, errors.getvalue())
            self.assertEqual(views, ["top", "side"])
            ask.assert_called_once()
            row = json.loads((Path(tmp) / "bayonet-0128" / "episode.json").read_text())
            self.assertEqual(row["renderer"], mode)
            self.assertEqual(len(row["calls"][0]["image_sha256"]), 2)
