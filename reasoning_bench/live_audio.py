"""Play the completed press waveform without delaying the viewer or policy."""

import shutil
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from tempfile import NamedTemporaryFile

import numpy as np
from blind_keys.control import AUDIO_HZ


class KeySpeaker:
    def __init__(self):
        self.player = shutil.which("afplay") or shutil.which("aplay")
        if not self.player:
            raise ValueError("--live-audio requires afplay (macOS) or aplay (Linux)")
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.failed = False

    def play(self, samples):
        self.executor.submit(self._play, samples)

    def _play(self, samples):
        if self.failed:
            return
        try:
            with NamedTemporaryFile(suffix=".wav") as temp:
                with wave.open(temp, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(AUDIO_HZ)
                    wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
                temp.flush()
                subprocess.run(
                    [self.player, temp.name],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                    check=True,
                )
        except (OSError, subprocess.SubprocessError) as exc:
            self.failed = True
            print(f"Live audio unavailable ({exc}). Continuing silently.", file=sys.stderr)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
