"""Escapement continuation must not expose the stop side or reset the physics."""

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
from marble_maze import gate_start
from marble_maze.bimanual import _pin_mount
from marble_maze.layout import cases
from marble_maze.servo import ServoTrial

from reasoning_bench.protocol import MARBLE
from reasoning_bench.replay import replay
from reasoning_bench.report import read_run
from reasoning_bench.robots import select_robot
from reasoning_bench.runner import run
from tests.test_agent import call
from tests.test_cycles_cache import fake_renderer
from tools.build_gate_start import build
from tools.check_marble_agent import audit


class GateStartTests(unittest.TestCase):
    def test_numeric_roundoff_only_in_the_recorded_so101_mount(self):
        raw = Path(gate_start.__file__).with_name("so101_mount.xml").read_bytes()
        world = ET.Element("worldbody")
        world.append(ET.fromstring(raw))
        original = ET.tostring(world)
        link = world.find(".//body[@name='left_lower_arm_link']")
        link.set("pos", "-0.11257 -0.028 -2e-16")
        self.assertNotEqual(ET.tostring(world), original)
        _pin_mount(world)
        self.assertEqual(ET.tostring(world), original)
        link = world.find(".//body[@name='left_lower_arm_link']")
        link.set("pos", "-0.11257 -0.028 1e-6")
        changed = ET.tostring(world)
        _pin_mount(world)
        self.assertEqual(ET.tostring(world), changed)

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
            track="servo",
            **kw,
        )

    def test_published_prefix_and_time(self):
        self.assertEqual(build(), Path(gate_start.__file__).with_suffix(".json").read_bytes())
        self.assertEqual(gate_start.counts(), {0: 268, 3: 308, 364: 304})
        for seed in (0, 3, 364):
            a, b = cases(seeds=(seed,), maze="escapement")
            self.assertEqual(gate_start.commands(a), gate_start.commands(b))
            with self.assertRaisesRegex(ValueError, "scene"):
                gate_start.commands(a, "bad")

    def test_no_early_stop_or_hidden_contact(self):
        _, arm = select_robot("so101", task=MARBLE)
        a, b = cases(maze="escapement")
        with closing(ServoTrial(a.layout, arm=arm)) as t:
            t.check_approach = True
            t.data.joint("check").qpos[0] = 0.1
            with self.assertRaisesRegex(ValueError, "engagement"):
                t.step([1, 1] + [0] * 10)
        with closing(ServoTrial(b.layout, arm=arm)) as t:
            with (
                patch.object(gate_start, "commands", return_value=[[0, 0] + [0.01] * 10] * 3),
                self.assertRaisesRegex(ValueError, "ended early"),
            ):
                gate_start.approach(t, b)
            self.assertFalse(t.check_approach)

    def test_corrected_prefixes_are_calibrated_with_their_own_contacts(self):
        path = Path(gate_start.__file__).with_name("gate_start_union.json")
        self.assertEqual(build(union_deck=True), path.read_bytes())
        union = gate_start.counts(union_deck=True)
        self.assertEqual(set(union), {0, 3, 364, *range(17, 23)})
        for seed, count in gate_start.counts().items():
            case = cases(seeds=(seed,), maze="escapement")[0]
            self.assertEqual(union[seed], count)
            self.assertNotEqual(
                gate_start.commands(case), gate_start.commands(case, union_deck=True)
            )
            original = json.loads(path.with_name("gate_start.json").read_bytes())[str(seed)]
            with self.assertRaisesRegex(ValueError, "scene"):
                gate_start.commands(case, original["scenes"][case.id], union_deck=True)

    def test_bad_union_handoffs_fail_before_policy_evaluation(self):
        _, arm = select_robot("so101", task=MARBLE)
        case = cases(seeds=(0,), maze="escapement")[0]
        with closing(ServoTrial(case.layout, arm=arm, union_deck=True)) as trial:
            trial.grasped = trial.lifted = True
            trial.data.qpos[2] = 0.05
            good = np.array([0.090, 0.054, 0.006])
            trial.local = good
            gate_start.check_handoff(trial)
            for drift in ([0, 0.01, 0], [0, 0, -0.00014], [0, 0, 0.004]):
                trial.local = good + drift
                with self.assertRaisesRegex(ValueError, "handoff"):
                    gate_start.check_handoff(trial)
            trial.local = good
            trial.velocity = np.array([0.015, 0.015])
            with self.assertRaisesRegex(ValueError, "handoff"):
                gate_start.check_handoff(trial)

    def test_forbidden_combinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.config(tmp, maze="escapement", start_at_gate=True)
            for options in (
                {"maze": "turnstile"},
                {"seeds": (1,)},
                {"camera": None},
                {"support": "contact"},
                {"occlusion": "simple"},
                {"share_reset": True},
            ):
                with self.subTest(**options), self.assertRaises(ValueError):
                    run(**(base | options))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_motor_history_and_frame_clock_are_bound(self):
        def probe(t):
            return np.full((16, 16, 3), t.steps % 256, dtype=np.uint8)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ServoTrial, "image", probe),
            patch("reasoning_bench.providers.resolve") as resolve,
        ):
            root = Path(tmp)
            resolve.return_value.decide.return_value = call("stop")
            result = run(
                **self.config(root, maze="escapement", start_at_gate=True, wrist_sensors=True)
            )
            self.assertEqual(result["mean_policy_actions"], 0)
            self.assertEqual(result["mean_actions"], 268)
            self.assertEqual(result["protocol"], gate_start.PROTOCOL)
            first, second = [p.kwargs for p in resolve.return_value.decide.call_args_list]
            self.assertEqual(first, second)
            request = json.loads(first["prompt"])
            self.assertEqual(request["previous"], [])
            self.assertEqual(request["image_times_ms"], [13300, 13350, 13400])
            self.assertEqual(request["measurements"]["remaining"], 332)
            self.assertEqual(request["measurements"]["grips"], [True, True])
            self.assertIn("already carrying", request["interface"])
            self.assertEqual(len(replay(root)), 2)
            self.assertEqual(audit(root)["calls"], 2)
            log = root / "episodes.jsonl"
            lines = log.read_text().splitlines()
            forged = json.loads(lines[0])
            forged["actions"][9][3] += 0.00001
            log.write_text(json.dumps(forged) + "\n" + lines[1] + "\n")
            with self.assertRaisesRegex(ValueError, "Changed gate approach"):
                read_run(root)

    def test_shared_cycles_reset_cli_path(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            fake_renderer() as (frames, _),
            patch("reasoning_bench.providers.resolve") as resolve,
        ):
            resolve.return_value.decide.return_value = call("stop")
            config = self.config(
                tmp, maze="runoff", ball="paired", renderer="cycles", share_reset=True
            )
            result = run(**config)
            self.assertTrue(result["share_reset"])
            self.assertEqual(frames, [1])
            self.assertEqual(len(replay(tmp)), 2)
            a, b = resolve.return_value.decide.call_args_list
            self.assertEqual(a.kwargs["images"], b.kwargs["images"])
