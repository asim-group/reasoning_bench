"""Verify that camera noise reaches a policy without encoding the hidden mechanism."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from lab.dock_sensor import expose
from PIL import Image

from examples.pendulum_dock import stroke
from reasoning_bench.cli import main


def chart(*_):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 140, 180)).save(buffer, "PNG")
    return buffer.getvalue()


class DockSensorTests(unittest.TestCase):
    def cli(self, *args, status=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = main(list(map(str, args)))
        self.assertEqual(code, status, err.getvalue())
        return out.getvalue()

    def test_draw_depends_on_camera_and_exposure(self):
        mode = {"profile": "dim", "seed": 23}
        png = chart()
        a = expose(png, mode, 1200, "side")
        self.assertEqual(a, expose(png, mode, 1200, "side"))
        for variant in (
            png,
            expose(png, mode, 1200, "top"),
            expose(png, mode, 1120, "side"),
            expose(png, dict(mode, seed=24), 1200, "side"),
            expose(png, dict(mode, profile="bright"), 1200, "side"),
        ):
            self.assertNotEqual(a, variant)

    @patch("lab.experiment.picture", chart)
    @patch("lab.agents.ask")
    def test_twin_observations_and_transmitted_pngs(self, ask):
        out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "draw"
        ask.side_effect = [
            ({"joints": moves, "skills": []}, "test") for moves in ([stroke(-100, 560, 60)], [])
        ] * 2
        summary = json.loads(
            self.cli(
                "run",
                "--task",
                "pendulum-dock",
                "--camera-only",
                "--model",
                "codex/test",
                "--motion-pair",
                "--seeds",
                96,
                97,
                "--camera-noise",
                "dim-blur",
                "--noise-seed",
                857,
                "--save-frames",
                "--out",
                out,
                "--json",
            )
        )
        self.assertEqual(summary["camera_noise"], {"profile": "dim-blur", "seed": 857})
        images = [call.args[4] for call in ask.call_args_list]
        self.assertEqual(images[:2], images[2:])
        self.assertEqual(len(set(images[0] + images[1])), 5)
        path = out / "pendulum-dock-0096" / "episode.json"
        row = json.loads(path.read_bytes())
        for i, frames in enumerate(images[:2]):
            for j, frame in enumerate(frames):
                self.assertEqual((path.parent / f"observation-{i}-{j}.png").read_bytes(), frame)
                self.assertEqual(
                    hashlib.sha256(frame).hexdigest(), row["calls"][i]["image_sha256"][j]
                )
        self.assertIn("Verified 2", self.cli("replay", out))
        row["camera_noise"]["seed"] += 1
        path.write_text(json.dumps(row))
        self.cli("replay", out, status=2)

    def test_invalid_profiles_are_rejected_before_agent_launch(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "bad"
        for task, args in (
            ("four-marbles", ["--camera-noise", "dim"]),
            ("pendulum-dock", ["--noise-seed", 1]),
            ("pendulum-dock", ["--camera-noise", "bright", "--noise-seed", -1]),
            ("pendulum-dock", ["--camera-noise", "bright", "--noise-seed", 2**32]),
        ):
            self.cli(
                "run",
                "--task",
                task,
                "--camera-only",
                "--model",
                "codex/test",
                *args,
                "--out",
                out,
                status=2,
            )
            self.assertFalse(out.exists())
