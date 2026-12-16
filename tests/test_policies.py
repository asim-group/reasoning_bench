"""Exercise both policy interfaces without a renderer or a model download."""

import base64
import io
import queue
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from reasoning_bench.policies import PolicyError, load_policy

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def choose(obs):
    return ">" if obs["step"] == 0 else "stop"


def worker(code):
    return "exec:" + shlex.join([sys.executable, "-u", "-c", code])


class PolicyTests(unittest.TestCase):
    def open(self, spec, **options):
        policy = load_policy(spec, **options)
        self.addCleanup(policy.close)
        return policy

    def test_imported_function(self):
        policy = self.open(f"{__name__}:choose")
        policy.reset()
        self.assertEqual(policy.act({"step": 0}), ">")
        self.assertEqual(policy.act({"step": 1}), "stop")

    def test_file_class_lifecycle(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "my policy.py"
            path.write_text(
                "class Agent:\n"
                "    def __init__(self): self.episodes = 0\n"
                "    def reset(self): self.episodes += 1\n"
                "    def act(self, obs): return 'U' if self.episodes == 1 else 'D'\n"
                "    def close(self):\n"
                "        with open(__file__ + '.log', 'a') as f: f.write('done')\n"
            )
            agent = self.open(f"{path}:Agent")
            for expected in ("U", "D"):
                agent.reset()
                self.assertEqual(agent.act({}), expected)
            agent.close()
            agent.close()
            self.assertEqual(Path(str(path) + ".log").read_text(), "done")

    def test_examples_are_equivalent_and_reset(self):
        py = self.open(f"{EXAMPLES / 'python_policy.py'}:Policy")
        command = shlex.join([sys.executable, "-u", str(EXAMPLES / "stdio_policy.py")])
        proc = self.open("exec:" + command)
        obs = {"track": "discrete", "state": [0, 2, 2]}
        for policy in (py, proc):
            for _ in range(2):
                policy.reset()
                self.assertEqual(policy.act(obs), ">")
                self.assertEqual(policy.act(obs), "U")
            policy.reset()
            self.assertEqual(policy.act({"track": "continuous"}), [0.2, 0.0, 0.0])

    def test_worker_stays_alive_and_png_is_lossless(self):
        proc = self.open(
            worker(
                "import json, sys\n"
                "episodes = 0\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line)\n"
                "    if req['op'] == 'reset':\n"
                "        episodes += 1\n"
                "        print(json.dumps({'ok': True}))\n"
                "    else:\n"
                "        print(json.dumps({'action': [episodes, req['obs'].get('rgb')]}))\n"
            )
        )
        proc.reset()
        self.assertEqual(proc.act({}), [1, None])
        proc.reset()
        pixels = np.arange(18, dtype=np.uint8).reshape((2, 3, 3))
        obs = {"rgb": pixels}
        episode, encoded = proc.act(obs)
        self.assertEqual(episode, 2)
        self.assertIs(obs["rgb"], pixels)
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            self.assertEqual(image.format, "PNG")
            np.testing.assert_array_equal(np.array(image), pixels)

    def test_invalid_specs(self):
        for spec in ("", "missing.py:Agent", "exec:", "exec:'unclosed", "builtins:None"):
            with self.subTest(spec=spec), self.assertRaises(PolicyError):
                load_policy(spec)

    def test_protocol_errors(self):
        for code, expected in (
            ("input()", "closed stdout"),
            ("input(); print('garbage')", "Invalid JSON"),
            ("input(); print('{}')", "Expected"),
            ('input(); print(\'{"error":"model failed"}\')', "model failed"),
        ):
            with self.subTest(code=code):
                proc = self.open(worker(code), timeout=5)
                with self.assertRaisesRegex(PolicyError, expected):
                    proc.reset()

    def test_deadline_for_blocked_read_and_write(self):
        for size in (0, 2_000_000):
            with self.subTest(size=size):
                proc = self.open(worker("import time; time.sleep(30)"), timeout=0.15)
                with self.assertRaisesRegex(PolicyError, "timed out"):
                    proc.act({"prompt": "x" * size})
                with self.assertRaisesRegex(PolicyError, "closed"):
                    proc.reset()

    def test_worker_deadline_uses_reply_time_during_slow_redraw(self):
        for received in (0.9, 1.1):
            with self.subTest(received=received), patch("reasoning_bench.policies.time") as clock:
                proc = self.open(worker("input()"), timeout=1)
                clock.monotonic.return_value = 0.0

                def redraw():
                    clock.monotonic.return_value = 1.2

                replies = [queue.Empty, (received, b'{"action":"U"}\n')]
                with patch.object(proc.responses, "get", side_effect=replies) as get:
                    if received < 1:
                        self.assertEqual(proc.act({}, on_wait=redraw), "U")
                    else:
                        with self.assertRaisesRegex(PolicyError, "timed out"):
                            proc.act({}, on_wait=redraw)
                    get.assert_called_with(timeout=0)


if __name__ == "__main__":
    unittest.main()
