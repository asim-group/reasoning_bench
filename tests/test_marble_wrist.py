"""Instrumented direct-joint fixture, measurements and audit."""

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.layout import pair
from marble_maze.servo import ServoTrial
from marble_maze.support import ContactStandTrial

from examples.servo_marble import pickup
from reasoning_bench.protocol import MARBLE, observation
from reasoning_bench.replay import replay
from reasoning_bench.report import read_run
from reasoning_bench.robots import select_robot
from reasoning_bench.runner import run
from tests.test_agent import call
from tools.check_marble_agent import audit


class WristTests(unittest.TestCase):
    def test_agent_estimate_requires_wrist_data_and_replays_both_requests(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ServoTrial, "image", return_value=np.zeros((8, 8, 3), dtype=np.uint8)),
            patch("reasoning_bench.providers.resolve") as resolve,
        ):
            root = Path(tmp)
            reply = call(
                "servo",
                left_grip=1,
                right_grip=1,
                left_mrad=[0, -14, -2, 16, 0],
                right_mrad=[0, -14, -2, 16, 0],
                ticks=7,
            )
            resolve.return_value.decide.side_effect = [reply, call("stop")] * 2
            kwargs = {
                "task": MARBLE,
                "maze": "runoff",
                "ball": "paired",
                "camera_only": True,
                "policy": "agent",
                "model": "codex/test",
                "progress": False,
                "out": root,
                "track": "servo",
                "tray_estimate": True,
            }
            with self.assertRaisesRegex(ValueError, "wrist-sensors"):
                run(**kwargs)
            stats = run(wrist_sensors=True, **kwargs)
            self.assertTrue(stats["tray_estimate"])
            self.assertEqual(len(replay(root)), 2)
            self.assertEqual(audit(root)["calls"], 4)
            first, second = [
                json.loads(c.kwargs["prompt"])["measurements"]
                for c in resolve.return_value.decide.call_args_list[:2]
            ]
            self.assertIsNone(first["tray_estimate"])
            self.assertEqual(set(second["tray_estimate"]), {"xy_mm", "vxy_mm_s"})
            source = root / "agent.json"
            record = json.loads(source.read_text())
            record.pop("tray_estimate")
            source.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "estimator setting"):
                audit(root)

    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task=MARBLE)
        cls.layout = pair(0, maze="runoff")[0]

    def test_sensors_do_not_change_motion_and_no_support_load_in_ball_metrics(self):
        with (
            closing(ContactStandTrial(self.layout, arm=self.arm)) as plain,
            closing(ContactStandTrial(self.layout, arm=self.arm, wrist_sensors=True)) as sensed,
        ):
            for k in range(29):
                move = [1, 1, *(pickup(k) - plain.data.ctrl)]
                plain.step(move)
                sensed.step(move)
                np.testing.assert_array_equal(plain.data.qpos, sensed.data.qpos)
                np.testing.assert_array_equal(plain.data.qvel, sensed.data.qvel)
            self.assertTrue(plain.lifted)
            self.assertEqual(plain.result(), sensed.result())
            self.assertEqual(plain.contact_steps, 0)
            self.assertLess(plain.peak, 0.06)
            self.assertFalse(plain.data.eq_active[plain.stand])
            with patch.object(ServoTrial, "image", return_value=np.zeros((16, 16, 3), np.uint8)):
                for t in (plain, sensed):
                    t.robot = "urdf"
                    packet = observation(
                        t, "servo", "", 29, None, True, task=MARBLE, camera_only=True
                    )
                    self.assertNotIn("marble", packet)
                    robot = packet["robot"]
                    if t is plain:
                        self.assertNotIn("midpoint_mm", robot)
                        self.assertNotIn("handle_wrenches", robot)
                    else:
                        np.testing.assert_allclose(robot["midpoint_mm"], [0, 0, 64], atol=1)
                        self.assertEqual([x[2] for x in robot["handle_wrenches"]], [0.9, 0.9])

    def test_reaction_matches_independent_weld_jacobian(self):
        with closing(ServoTrial(self.layout, arm=self.arm, wrist_sensors=True)) as t:
            for k in range(29):
                t.step([1, 1, *(pickup(k) - t.data.ctrl)])
            data = t.data
            original = t._integrate
            trace = []

            def sample():
                original()
                readings = []
                for idx, grip in enumerate(t.grips):
                    mask = (data.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY) & (
                        data.efc_id == grip
                    )
                    selected = np.where(mask, data.efc_force, 0.0)
                    result = np.empty(t.model.nv)
                    mj.mj_mulJacTVec(t.model, data, result, selected)
                    radius = data.geom_xpos[t.handles[idx]] - data.xpos[t.board]
                    torque = data.xmat[t.board].reshape(3, 3) @ result[3:6] - np.cross(
                        radius, result[:3]
                    )
                    readings.append([*result[:3], *torque])
                trace.append(readings)

            t._integrate = sample
            t.step([1, 1] + [0, 0, 0, 0, 0.003] * 2)
            self.assertFalse(t.done, t.reason)
            self.assertEqual(len(trace), 50)
            np.testing.assert_allclose(t.wrenches, trace[-10:], atol=1e-10)
            reading = t.pad_readings(t.encoder_zero)
            self.assertEqual(reading["midpoint_mm"], [0, 0, 0])
            spacing = np.array([0.05] * 3 + [0.002] * 3)
            np.testing.assert_allclose(
                reading["handle_wrenches"],
                np.rint(np.mean(trace[-10:], axis=0) / spacing) * spacing,
            )
            self.assertGreater(np.linalg.norm(np.asarray(reading["handle_wrenches"])[:, 3:]), 0.01)
            reading["handle_wrenches"][0][2] = 100
            self.assertLess(t.pad_readings(t.encoder_zero)["handle_wrenches"][0][2], 2)

    def test_condition_logged_replayed_and_only_available_on_servo(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ServoTrial, "image", return_value=np.zeros((8, 8, 3), dtype=np.uint8)),
            patch("reasoning_bench.providers.resolve") as resolve,
        ):
            root = Path(tmp)
            reply = call(
                "servo",
                left_grip=1,
                right_grip=1,
                left_mrad=[0, -14, -2, 16, 0],
                right_mrad=[0, -14, -2, 16, 0],
                ticks=7,
            )
            resolve.return_value.decide.side_effect = [reply, call("stop")] * 2
            kwargs = {
                "task": MARBLE,
                "maze": "runoff",
                "ball": "paired",
                "camera_only": True,
                "support": "contact",
                "wrist_sensors": True,
                "policy": "agent",
                "model": "codex/test",
                "progress": False,
                "out": root,
            }
            with self.assertRaisesRegex(ValueError, "servo"):
                run(**kwargs)
            stats = run(track="servo", **kwargs)
            self.assertTrue(stats["wrist_sensors"])
            self.assertEqual(stats["support"], "contact")
            self.assertEqual(len(replay(root)), 2)
            self.assertEqual(audit(root)["calls"], 4)
            first, second, other, _ = [
                json.loads(c.kwargs["prompt"]) for c in resolve.return_value.decide.call_args_list
            ]
            self.assertEqual(first, other)
            self.assertIn("handle_wrenches", first["interface"])
            self.assertEqual(first["measurements"]["robot"]["handle_wrenches"], [[0] * 6] * 2)
            self.assertGreater(second["measurements"]["robot"]["midpoint_mm"][2], 10)
            source = root / "run.json"
            record = json.loads(source.read_text())
            record.pop("wrist_sensors")
            source.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                read_run(root)
