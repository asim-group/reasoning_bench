"""Verify Blind Keys sound timing without rendering or installing FFmpeg."""

import unittest
from contextlib import closing

import numpy as np
from blind_keys.control import AUDIO_HZ, TOUCH_HZ, KeyTrial
from blind_keys.layout import pair

from reasoning_bench.replay import _FPS, _KeyAudio


class ReplayAudioTest(unittest.TestCase):
    def test_sensor_waveforms_start_on_first_contact_frame(self):
        layout = pair(0)[0]
        # Two one-second strokes and the replay's initial and final stills.
        expected = np.zeros(2 * AUDIO_HZ + 2 * AUDIO_HZ // _FPS, dtype="<f4")
        for sensors in ("both", "audio"):
            sound = _KeyAudio()
            with closing(KeyTrial(layout, sensors=sensors, on_frame=sound.frame)) as trial:
                sound.frame(trial)
                for i, action in enumerate(("tap 0", f"play {layout.order[-1]}")):
                    trial.step(action)
                    sound.after_step(trial)
                    if sensors == "both":
                        reading = trial.readings()
                        # The touch trace starts after the 200 ms travel phase.
                        tick = 200 + np.flatnonzero(reading["touch"])[0] + 1
                        frame = int(np.ceil(tick * _FPS / TOUCH_HZ))
                        start = i * AUDIO_HZ + frame * AUDIO_HZ // _FPS
                        expected[start : start + len(reading["audio"])] = reading["audio"]
                self.assertEqual(trial.reason, "wrong_key")
                sound.frame(trial)
                np.testing.assert_array_equal(np.frombuffer(sound.pcm, dtype="<f4"), expected)
