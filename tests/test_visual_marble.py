"""Camera, proprioception and command history boundaries on the SO-101 pair."""

import base64
import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from marble_maze.control import MarbleTrial, handles
from marble_maze.layout import pair
from PIL import Image

from examples.astra import tilt, worker
from reasoning_bench.policies import PolicyError, _wire_obs
from reasoning_bench.protocol import MARBLE, TASKS, make_trial, observation
from reasoning_bench.providers import ToolResponseError, resolve
from reasoning_bench.replay import replay
from reasoning_bench.report import read_run
from reasoning_bench.robot_tools import describe, instructions, tools_for
from reasoning_bench.robots import select_robot
from reasoning_bench.runner import run
from tools.check_marble_agent import audit


def request(t):
    return observation(
        t, "continuous", TASKS[MARBLE].prompt, t.steps, None, False, task=MARBLE, camera_only=True
    )


def frame(t):
    return np.full((8, 8, 3), t.steps, dtype=np.uint8)


def reply(name, **kwargs):
    return {"call": {"name": name, "arguments": kwargs}}, "gpt-6.3-astra"


def color(data):
    with Image.open(io.BytesIO(data)) as im:
        return im.getpixel((0, 0))[0]


class VisualMarbleTests(unittest.TestCase):
    def begin(self, variant=0, camera=True):
        robot, arm = select_robot("so101", task=MARBLE)
        trial = make_trial(
            "continuous",
            pair(0, maze="precision")[variant],
            task=MARBLE,
            robot=robot,
            arm=arm,
            camera_only=camera,
            occlusion="hard",
        )
        self.addCleanup(trial.close)
        return trial

    def test_worker_wire_preserves_timing_and_detached_frames(self):
        t = self.begin()
        with (
            patch.object(MarbleTrial, "image", frame),
            patch.object(t, "marble", side_effect=AssertionError("privileged ball access")),
        ):
            for step in range(4):
                obs = request(t)
                self.assertNotIn("marble", obs)
                self.assertNotIn("marble", describe(obs))
                self.assertNotIn("vx", instructions(obs))
                self.assertNotIn("vx", obs["instructions"])
                self.assertEqual(obs["time_ms"], step * 50)
                window = list(range(max(0, step - 2), step + 1))
                self.assertEqual(obs["frame_times_ms"], [i * 50 for i in window])
                wire = json.loads(json.dumps(_wire_obs(obs), allow_nan=False))
                samples = [*wire["rgb_history"], wire["rgb"]]
                self.assertEqual([color(base64.b64decode(x)) for x in samples], window)
                obs["rgb"][:] = 99
                obs["robot"]["qpos"][0] += 20
                if obs["rgb_history"]:
                    obs["rgb_history"][0][:] = 88
                self.assertEqual(wire, _wire_obs(request(t)))
                t.step(handles(0))

    def test_unmodified_dynamics_and_legacy_access(self):
        legacy, fresh = self.begin(camera=False), self.begin()
        self.assertEqual(fresh.scene_hash, legacy.scene_hash)
        self.assertNotEqual(
            fresh.model.light_castshadow.tolist(), legacy.model.light_castshadow.tolist()
        )
        for cmd in [handles(0)] * 14 + [handles(0.064)] * 22 + [handles(0.064, 0.02)] * 4:
            for t in (legacy, fresh):
                t.step(cmd)
            np.testing.assert_array_equal(legacy.data.qpos, fresh.data.qpos)
            np.testing.assert_array_equal(legacy.data.qvel, fresh.data.qvel)
        old = observation(legacy, "continuous", "game", legacy.steps, None, False, task=MARBLE)
        self.assertEqual(old["marble"], fresh.marble())
        self.assertNotIn("frame_times_ms", old)

    def test_codex_sends_three_recent_frames_and_no_position_history(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(MarbleTrial, "image", frame),
            patch(
                "lab.agents.ask",
                side_effect=[
                    reply("pick_up"),
                    reply("tilt", roll_deg=2, pitch_deg=0, ticks=4),
                    reply("tilt", roll_deg=0, pitch_deg=0, ticks=1),
                    reply("stop"),
                ]
                * 2,
            ) as api,
            patch.object(MarbleTrial, "marble", side_effect=AssertionError("hidden ball")),
        ):
            root = Path(tmp)
            result = run(
                task=MARBLE,
                maze="precision",
                policy="agent",
                occlusion="hard",
                camera_only=True,
                out=root,
                save_frames=True,
                progress=False,
                model="codex/gpt-6.3-astra",
                max_calls=4,
            )
            self.assertTrue(result["camera_only"] and result["rgb"])
            self.assertFalse(result["privileged"])
            self.assertEqual(len(replay(root)), 2)
            events = [
                json.loads(line) for line in (root / "decisions.jsonl").read_text().splitlines()
            ]
            events = [e for e in events if e["status"] != "end"]
            self.assertEqual(len(events), 8)
            for i, call in enumerate(api.call_args_list):
                samples = ([0], [34, 35, 36], [38, 39, 40], [39, 40, 41])[i % 4]
                prompt = json.loads(call.args[2])
                self.assertEqual(prompt["image_times_ms"], [50 * j for j in samples])
                self.assertEqual([color(raw) for raw in call.args[4]], samples)
                self.assertNotIn('"marble":', json.dumps(events[i]))
                self.assertNotIn("nearest cell", call.args[2])
                self.assertEqual(prompt, events[i]["request"])
                for digest, raw in zip(events[i]["image_sha256"], call.args[4], strict=True):
                    self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
                    self.assertEqual(raw, (root / "frames" / f"{digest}.png").read_bytes())
            proof = audit(root)
            self.assertEqual(proof["calls"], 8)
            self.assertEqual(list(proof["exposures"].values()), [10, 10])
            self.assertTrue(proof["checked_saved_pngs"])
            self.assertEqual(api.call_count, 8)
            png = root / "frames" / (events[0]["image_sha256"][0] + ".png")
            png.write_bytes(b"modified")
            with self.assertRaisesRegex(PolicyError, "saved PNG"):
                audit(root)
            path = root / "run.json"
            meta = json.loads(path.read_bytes())
            for key, changed in (
                ("camera_only", False),
                ("rgb", False),
                ("instructions", TASKS[MARBLE].instructions["continuous"]),
            ):
                path.write_text(json.dumps({**meta, key: changed}))
                with self.assertRaises(ValueError):
                    read_run(root)

    def test_look_never_advances_physics_or_discloses_unsent_frames(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(MarbleTrial, "image", frame),
            patch(
                "lab.agents.ask", side_effect=[reply("pick_up"), reply("look"), reply("stop")] * 2
            ) as api,
        ):
            run(
                task=MARBLE,
                policy="agent",
                images="on-demand",
                camera_only=True,
                out=tmp,
                progress=False,
                model="codex/gpt-6.3-astra",
                max_calls=3,
            )
            for i, call in enumerate(api.call_args_list):
                prompt = json.loads(call.args[2])
                self.assertEqual(prompt["measurements"]["step"], (0, 36, 36)[i % 3])
                self.assertEqual("image_times_ms" in prompt, i % 3 == 2)
                self.assertEqual(len(call.args[4]), (0, 0, 3)[i % 3])

    def test_signed_in_cli_uses_only_declared_operations(self):
        client = resolve("codex/gpt-6.3-astra")
        t = self.begin()
        with patch.object(MarbleTrial, "image", frame):
            tools = tools_for(request(t))
        with (
            patch("lab.agents.ask", return_value=reply("teleport")),
            self.assertRaises(ToolResponseError),
        ):
            client.decide(system="control", prompt="go", images=[], timeout=30, tools=tools)
        with self.assertRaises(ValueError):
            resolve("codex/gpt-6.3-astra", base_url="https://invalid.invalid")
        with self.assertRaises(ValueError):
            resolve("codex/invalid/path")

    def test_legacy_astra_direct_tilt_consumes_same_public_frames(self):
        t = self.begin()
        with patch.object(MarbleTrial, "image", frame):
            for i in range(3):
                obs = _wire_obs(request(t))
                t.step(handles(0))

        def fake(cmd, **kwargs):
            images = [Path(cmd[j + 1]).read_bytes() for j, v in enumerate(cmd) if v == "--image"]
            self.assertEqual([color(im) for im in images], [0, 1, 2])
            self.assertNotIn("nearest cell", kwargs["input"])
            self.assertNotIn("marble_after", kwargs["input"])
            return subprocess.CompletedProcess(cmd, 0, '{"moves":[]}', f"model: {worker.MODEL}\n")

        with patch("examples.astra.worker.subprocess.run", side_effect=fake):
            self.assertEqual(worker.decide(obs, []), [])
        actor = tilt.TiltAgent(
            lambda o, h: [] if h else [{"ticks": 1, "roll_deg": 0, "pitch_deg": 0}]
        )
        actor.lifted = True
        actor.act(obs)
        self.assertEqual(actor.act(obs), "stop")
        self.assertNotIn("marble_after", actor.history[-1])

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_actual_hidden_pair_has_identical_robot_and_image_requests(self):
        a, b = self.begin(), self.begin(1)
        for t in (a, b):
            request(t)
            for i in range(36):
                t.step(handles(0 if i < 14 else 0.064))
                if i >= 33:
                    t.capture()
        left, right = _wire_obs(request(a)), _wire_obs(request(b))
        self.assertEqual(left["frame_times_ms"], [1700, 1750, 1800])
        self.assertTrue(left == right)
        self.assertEqual(len(left["rgb_history"]), 2)
