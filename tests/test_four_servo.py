"""Verify the image boundary, motor protocol and replay of the four-ball tray."""

import io
import json
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from four_marbles.layout import pair
from four_marbles.servo import FourServoTrial
from marble_maze.bimanual import TwoArms

from examples.servo_marble import pickup
from reasoning_bench.cli import main
from reasoning_bench.policies import PolicyError
from reasoning_bench.protocol import FOUR_MARBLES, FOUR_SERVO, observation
from reasoning_bench.replay import replay
from reasoning_bench.report import read_run
from reasoning_bench.robot_tools import estimate_tray, servo_warning
from reasoning_bench.robots import select_robot
from tests.test_agent import call
from tools.check_marble_agent import audit
from tools.compare_cycles_agent import compare
from tools.refine_servo import audit as refine


class FourServoTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.arm = select_robot("so101", task=FOUR_MARBLES)[1]
        self.decide = self.enterContext(
            patch("reasoning_bench.providers.resolve")
        ).return_value.decide
        self.enterContext(
            patch.object(FourServoTrial, "image", return_value=np.zeros((8, 8, 3), np.uint8))
        )
        self.flags = [
            "run",
            "--task",
            FOUR_MARBLES,
            "--model",
            "codex/test",
            "--interface",
            "servo",
            "--robot",
            "so101",
            "--out",
            str(self.root),
            "--json",
        ]

    def cli(self, *args, status=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main([*self.flags, *args]), status, err.getvalue())
        return err.getvalue() if status else json.loads(out.getvalue())

    def test_policy_sees_only_recent_images_and_robot_state(self):
        with (
            patch.object(TwoArms, "command", side_effect=AssertionError("IK")),
            patch.object(TwoArms, "loaded_command", side_effect=AssertionError("IK")),
            closing(FourServoTrial(pair(1)[1], arm=self.arm, union_deck=True)) as t,
        ):
            t.robot = "urdf"
            for step in range(32):
                obs = observation(
                    t, "servo", "goal", step, None, True, task=FOUR_MARBLES, camera_only=True
                )
                self.assertEqual(obs["remaining"], 1200 - step)
                self.assertFalse(
                    {"marbles", "occupied", "pockets", "marble", "seated", "id", "layout", "seed"}
                    & obs.keys()
                )
                self.assertEqual(
                    obs["frame_times_ms"], list(range(max(0, step - 2) * 50, step * 50 + 1, 50))
                )
                if step:
                    self.assertFalse(obs["rgb_history"][-1].any())
                obs["rgb"][:] = 1
                t.step([1, 1, *(pickup(step) - obs["robot"]["target_rad"])])
            self.assertTrue(t.lifted)
            self.assertEqual(t.local.shape, (4, 3))
            self.assertGreater(t.data.qpos[2], 0.06)
            self.assertLess(t.max_moment, 0.01)
            self.assertFalse(t.reason)
            t.step([-1, 0, *([0] * 10)])
            self.assertEqual(t.reason, "released")

    def test_direct_agent_requests_and_replay(self):
        move = call(
            "servo", left_grip=1, right_grip=1, left_mrad=[0] * 5, right_mrad=[0] * 5, ticks=6
        )
        self.decide.side_effect = [move, call("stop")] * 2
        stats = self.cli(
            "--camera-only",
            "--wrist-sensors",
            "--tray-estimate",
            "--union-deck",
            "--ball",
            "paired",
            "--camera",
            "skylight",
            "--save-frames",
        )
        self.assertEqual(stats["protocol"], FOUR_SERVO)
        self.assertEqual(stats["mean_seated"], 0)
        self.assertTrue(stats["tray_estimate"])
        requests = self.decide.call_args_list
        self.assertEqual(requests[0].kwargs["prompt"], requests[2].kwargs["prompt"])
        self.assertEqual([x["name"] for x in requests[0].kwargs["tools"]], ["servo", "stop"])
        msg = json.loads(requests[1].kwargs["prompt"])
        self.assertEqual(msg["image_times_ms"], [200, 250, 300])
        self.assertEqual(len(requests[1].kwargs["images"]), 3)
        self.assertIn("four orange marbles", msg["interface"])
        self.assertNotIn("pick_up", msg["interface"])
        self.assertNotIn("occupied", msg["interface"])
        sensors = msg["measurements"]
        self.assertEqual(sensors["tray_estimate"], estimate_tray(sensors))
        self.assertLess(np.linalg.norm(sensors["tray_estimate"]["xy_mm"]), 1.0)
        self.assertEqual(len(replay(self.root)), 2)
        self.assertEqual(audit(self.root)["calls"], 4)
        with self.assertRaisesRegex(ValueError, "multiple"):
            refine(self.root, 51)
        for held in (0, 100):
            traces = refine(self.root, held)["trials"]
            self.assertEqual(len(traces), 4)
            for trace in traces:
                for metrics in trace["step_us"].values():
                    self.assertEqual(metrics["steps"], 6 + held // 50)
                    self.assertEqual(metrics["seated"], 0)
        _, rows, _ = read_run(self.root)
        self.assertEqual({row["construction"] for row in rows}, {"diagonal", "opposite"})
        self.assertNotEqual(rows[0]["scene_sha256"], rows[1]["scene_sha256"])
        for change in (
            {"construction": rows[1]["construction"]},
            {"seated": 5},
            {"best_seated": True},
            {"actions": [[0] * 5] * 6},
            {"union_deck": False},
            {"dwell_ms": 2},
        ):
            forged = [dict(rows[0], **change), rows[1]]
            (self.root / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in forged))
            with self.assertRaises(ValueError):
                read_run(self.root)

    def test_invalid_sensor_and_mount_combinations(self):
        for args in (
            (),
            ("--camera-only", "--camera", "inspection"),
            ("--camera-only", "--camera", "diffuse", "--renderer", "cycles"),
            ("--camera-only", "--camera", "perspective", "--share-reset"),
            ("--camera-only", "--servo-monitor"),
            ("--camera-only", "--camera", "perspective", "--renderer", "cycles", "--share-reset"),
            ("--camera-only", "--robot", "yam"),
            ("--camera-only", "--support", "contact"),
            ("--camera-only", "--start-at-gate"),
            ("--camera-only", "--ball", "shell"),
        ):
            self.cli(*args, status=2)
        i = self.flags.index("--interface")
        del self.flags[i : i + 2]
        self.assertIn("only on the servo track", self.cli("--ball", "paired", status=2))
        self.decide.assert_not_called()

    def test_perspective_and_cycles_request_contract(self):
        self.decide.side_effect = [call("stop")] * 2
        summary = self.cli(
            "--maze",
            "shallow",
            "--camera-only",
            "--camera",
            "perspective",
            "--renderer",
            "cycles",
            "--ball",
            "paired",
            "--save-frames",
        )
        self.assertTrue(summary["share_reset"])
        self.assertEqual(summary["renderer"], "cycles")
        msg = json.loads(self.decide.call_args_list[0].kwargs["prompt"])
        self.assertIn("32.5 degrees", msg["interface"])
        self.assertNotIn("overhead", msg["interface"])
        self.assertEqual(msg["measurements"]["renderer"], "cycles")
        self.assertEqual(msg["measurements"]["camera"], "perspective")
        self.assertEqual(audit(self.root)["calls"], 2)
        meta, _, _ = read_run(self.root)
        self.assertNotIn("overhead", meta["instructions"])
        for field in ("camera", "renderer", "share_reset"):
            altered = dict(meta)
            del altered[field]
            (self.root / "run.json").write_text(json.dumps(altered))
            with self.assertRaises(ValueError):
                read_run(self.root)

    def test_monitor_uses_only_public_jacobians_and_wrist_packets(self):
        jacobian = np.zeros((2, 6, 5))
        jacobian[:, 2, 0] = [100, 200]
        loads = np.zeros((2, 6))
        robot = {"pad_jacobian": jacobian, "handle_wrenches": loads}
        m = {"grasped": True, "proprio": [0, 0, 0.069], "robot": robot}
        action = [0.0] * 12
        action[2] = action[7] = 0.020
        self.assertIsNone(servo_warning(m, action))
        action[2] = 0.021
        self.assertEqual(
            servo_warning(m, action), {"reason": "height", "next_z_mm": 72.05, "peak_nm": 0.0}
        )
        action[2] = 0.0
        loads[1] = [3, 0, 0, 0.081, -0.108, 0]
        self.assertEqual(servo_warning(m, action)["reason"], "moment")
        self.assertIsNone(servo_warning({"grasped": False}, action))

    def test_monitor_reexposes_the_last_three_ticks_without_editing_commands(self):
        move = call(
            "servo", left_grip=1, right_grip=1, left_mrad=[0] * 5, right_mrad=[0] * 5, ticks=8
        )
        self.decide.side_effect = [move, call("stop")] * 2
        warning = {"reason": "moment", "next_z_mm": 0.0, "peak_nm": 0.14}
        with patch(
            "reasoning_bench.robot_tools.servo_warning",
            side_effect=lambda packet, command: warning if packet["step"] == 3 else None,
        ):
            summary = self.cli(
                "--camera-only", "--wrist-sensors", "--servo-monitor", "--save-frames"
            )
            self.assertTrue(summary["servo_monitor"])
            msg = json.loads(self.decide.call_args_list[1].kwargs["prompt"])
            self.assertEqual(msg["image_times_ms"], [50, 100, 150])
            self.assertEqual(msg["previous"][0]["executed"], 3)
            self.assertEqual(msg["previous"][0]["result"]["servo_warning"], warning)
            self.assertEqual(audit(self.root)["calls"], 4)
        self.assertEqual(len(replay(self.root)), 2)
        _, rows, _ = read_run(self.root)
        self.assertEqual([row["steps"] for row in rows], [3, 3])
        self.assertEqual(rows[0]["actions"], [[1, 1, *([0] * 10)]] * 3)

    def test_interior_twin_goals_deck_and_replay(self):
        move = call(
            "servo", left_grip=1, right_grip=1, left_mrad=[0] * 5, right_mrad=[0] * 5, ticks=2
        )
        self.decide.side_effect = [move, call("stop")] * 2
        result = self.cli("--maze", "stagger", "--camera-only", "--ball", "paired", "--save-frames")
        self.assertEqual(result["maze"], "stagger")
        self.assertTrue(result["union_deck"])
        requests = self.decide.call_args_list
        self.assertEqual(requests[0].kwargs["prompt"], requests[2].kwargs["prompt"])
        first = json.loads(requests[0].kwargs["prompt"])
        self.assertIn("shallow teal pockets", first["goal"])
        self.assertIn("interior recesses", first["interface"])
        self.assertNotIn("corner", first["interface"])
        self.assertEqual(audit(self.root)["calls"], 4)
        self.assertEqual(len(replay(self.root)), 2)
        meta, _, cases = read_run(self.root)
        self.assertEqual(cases[0].layout, cases[1].layout)
        self.assertTrue(all(c.id.startswith("fs-") and c.layout.staggered for c in cases))
        for field in ("maze", "union_deck"):
            altered = dict(meta)
            del altered[field]
            (self.root / "run.json").write_text(json.dumps(altered))
            with self.assertRaises(ValueError):
                read_run(self.root)

    def test_guarded_twin_commands_and_unmodified_physical_replay(self):
        move = call(
            "servo", left_grip=1, right_grip=1, left_mrad=[0] * 5, right_mrad=[0] * 5, ticks=3
        )
        self.decide.side_effect = [move, call("stop")] * 2
        summary = self.cli(
            "--maze", "deflect", "--camera-only", "--ball", "paired", "--save-frames"
        )
        self.assertEqual(summary["maze"], "deflect")
        self.assertTrue(summary["union_deck"])
        requests = self.decide.call_args_list
        self.assertEqual(requests[0].kwargs["prompt"], requests[2].kwargs["prompt"])
        msg = json.loads(requests[0].kwargs["prompt"])
        self.assertIn("raised guards", msg["goal"])
        self.assertIn("wide interior", msg["interface"])
        for key in ("shallow_pair", "pockets", "marbles", "occupied", "construction"):
            self.assertNotIn(key, msg["measurements"])
        self.assertEqual(audit(self.root)["calls"], 4)
        self.assertEqual(len(replay(self.root)), 2)
        meta, rows, cases = read_run(self.root)
        self.assertTrue(all(c.id.startswith("fd-") and c.layout.guarded for c in cases))
        self.assertNotEqual(rows[0]["scene_sha256"], rows[1]["scene_sha256"])
        meta["maze"] = "shallow"
        (self.root / "run.json").write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            read_run(self.root)

    def test_impact_clock_is_verified_and_hidden_from_the_agent(self):
        for maze in ("classic", "stagger", "shallow"):
            self.cli("--maze", maze, "--camera-only", "--refine-impacts", status=2)
            self.assertFalse((self.root / "run.json").exists())
        move = call(
            "servo", left_grip=1, right_grip=1, left_mrad=[0] * 5, right_mrad=[0] * 5, ticks=2
        )
        self.decide.side_effect = [move, call("stop")] * 2
        summary = self.cli(
            "--maze",
            "deflect",
            "--camera-only",
            "--ball",
            "paired",
            "--wrist-sensors",
            "--refine-impacts",
            "--save-frames",
        )
        self.assertTrue(summary["refine_impacts"])
        self.assertEqual(summary["refined_ms"], 0)
        for request in self.decide.call_args_list:
            for name in ("impact_triggers", "refined_ms", "refine_impacts"):
                self.assertNotIn(name, request.kwargs["prompt"])
        self.assertEqual(audit(self.root)["calls"], 4)
        self.assertEqual(len(replay(self.root)), 2)
        meta, rows, _ = read_run(self.root)
        del meta["refine_impacts"]
        (self.root / "run.json").write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            read_run(self.root)
        for row in rows:
            for name in ("refine_impacts", "impact_triggers", "refined_ms"):
                del row[name]
        (self.root / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "Scene changed"):
            replay(self.root)

    def test_wide_mixed_depths_do_not_leak_into_agent_requests(self):
        self.decide.side_effect = [call("stop")] * 2
        self.cli("--maze", "shallow", "--camera-only", "--ball", "paired", "--save-frames")
        requests = self.decide.call_args_list
        self.assertEqual(requests[0].kwargs["prompt"], requests[1].kwargs["prompt"])
        msg = json.loads(requests[0].kwargs["prompt"])
        self.assertIn("Two of the four pockets", msg["goal"])
        self.assertNotIn("corner", msg["interface"])
        self.assertNotIn("shallow_pair", requests[0].kwargs["prompt"])
        self.assertEqual(audit(self.root)["calls"], 2)
        changed = np.zeros((8, 8, 3), dtype=np.uint8)
        changed[2, 4, 1] = 1
        with patch.object(FourServoTrial, "image", return_value=changed):
            with self.assertRaisesRegex(PolicyError, "rendered PNG"):
                audit(self.root)
            diagnostic = compare(self.root)
            self.assertFalse(diagnostic["fresh_pixels_exact"])
            self.assertEqual(diagnostic["archive"]["calls"], 2)
            self.assertEqual([x["pixels_changed"] for x in diagnostic["comparisons"]], [1, 1])
