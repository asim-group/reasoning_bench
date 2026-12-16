"""Verify spectator sound without a display or access to the system audio device."""

import io
import tempfile
import threading
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from blind_keys.control import AUDIO_HZ

from reasoning_bench.cli import main
from reasoning_bench.live import LiveViewer
from reasoning_bench.live_audio import KeySpeaker


def tap_once(obs):
    return "tap 0" if not obs["step"] else "stop"


class LiveAudioTests(unittest.TestCase):
    def run_cli(self, out, *flags, task="blind-keys"):
        args = [
            "run",
            "--task",
            task,
            "--robot",
            "carriage",
            "--policy",
            f"{__name__}:tap_once",
            "--out",
            str(out),
            *flags,
        ]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            status = main(args)
        return status, err.getvalue()

    @patch("reasoning_bench.live.LiveViewer")
    def test_only_live_audio_conditions_can_enable_sound(self, viewer_cls):
        with tempfile.TemporaryDirectory() as root:
            for sensors in ("touch", "none"):
                status, error = self.run_cli(root, "--live", "--live-audio", "--sensors", sensors)
                self.assertEqual(status, 2)
                self.assertIn("--live-audio", error)
            self.assertEqual(self.run_cli(root, "--live-audio")[0], 2)
            self.assertEqual(
                self.run_cli(root, "--live", "--live-audio", task="linked-mazes")[0], 2
            )
            viewer_cls.assert_not_called()
            viewer = viewer_cls.return_value
            for sensors in ("touch", "audio", "both"):
                folder = Path(root) / sensors
                args = ["--live", "--sensors", sensors]
                status, error = self.run_cli(folder / "muted", *args)
                self.assertEqual(status, 0, error)
                viewer.enable_audio.assert_not_called()
                viewer.after_press.reset_mock()
                if sensors != "touch":
                    status, error = self.run_cli(folder / "sound", *args, "--live-audio")
                    self.assertEqual(status, 0, error)
                    viewer.enable_audio.assert_called_once_with()
                    self.assertEqual(viewer.after_press.call_count, 2)
                    for name in ("run.json", "episodes.jsonl", "summary.json"):
                        self.assertEqual(
                            (folder / "muted" / name).read_bytes(),
                            (folder / "sound" / name).read_bytes(),
                        )
                viewer.reset_mock()

    def test_missing_player_is_explicit(self):
        with (
            patch("reasoning_bench.live_audio.shutil.which", return_value=None),
            self.assertRaisesRegex(ValueError, "afplay"),
        ):
            KeySpeaker()

    def test_only_new_audio_is_sent_to_the_player(self):
        viewer = LiveViewer.__new__(LiveViewer)
        viewer.window = None
        trial = Mock(reason="")
        viewer.after_press(trial)
        trial.readings.assert_not_called()
        speaker = viewer.speaker = Mock()
        trial.readings.return_value = {"touch": [0.2]}
        viewer.after_press(trial)
        trial.readings.return_value = {"audio": [0.1, 0.3]}
        trial.reason = "probe_limit"
        viewer.after_press(trial)
        speaker.play.assert_not_called()
        trial.reason = "success"
        viewer.after_press(trial)
        speaker.play.assert_called_once_with([0.1, 0.3])
        viewer.close()
        viewer.after_press(trial)
        speaker.close.assert_called_once_with()
        self.assertEqual(speaker.play.call_count, 1)

    @patch("reasoning_bench.live_audio.shutil.which", return_value="/usr/bin/afplay")
    @patch("reasoning_bench.live_audio.subprocess.run")
    def test_mono_wave_file_played_off_main_thread_then_deleted(self, run, which):
        def capture(cmd, **kwargs):
            with wave.open(cmd[1], "rb") as wav:
                captures.append((wav.getparams(), wav.readframes(3), threading.current_thread()))

        captures = []
        run.side_effect = capture
        speaker = KeySpeaker()
        speaker.play([0.5, 0.0, -0.5])
        speaker.executor.shutdown(wait=True)
        speaker.close()
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[0], "/usr/bin/afplay")
        self.assertFalse(Path(cmd[1]).exists())
        params, pcm, thread = captures[0]
        self.assertIsNot(thread, threading.current_thread())
        self.assertEqual((params.nchannels, params.sampwidth, params.framerate), (1, 2, AUDIO_HZ))
        np.testing.assert_array_equal(np.frombuffer(pcm, dtype="<i2"), [16383, 0, -16383])
