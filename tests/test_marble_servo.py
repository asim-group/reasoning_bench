"""Policy boundary and mechanical checks for the SO-101 direct servo track."""

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.bimanual import TwoArms
from marble_maze.layout import pair
from marble_maze.servo import ServoTrial, valid_action

from reasoning_bench.arm import ArmDrive
from reasoning_bench.protocol import MARBLE, observation
from reasoning_bench.replay import replay
from reasoning_bench.report import read_run
from reasoning_bench.robot_tools import commands, tools_for
from reasoning_bench.robots import select_robot
from reasoning_bench.runner import run
from tests.test_agent import call
from tools.check_marble_agent import audit
from tools.check_servo_fixture import calibration, scripts

HOLD = [1, 1] + [0] * 10
IMAGE = np.zeros((32, 32, 3), dtype=np.uint8)


class ServoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task=MARBLE)
        cls.layout = pair(0, maze="runoff")[0]

    def trial(self):
        return ServoTrial(self.layout, arm=self.arm)

    def test_action_contract(self):
        self.assertTrue(valid_action([1, -1] + [0.05, -0.05] * 5))
        for bad in ([1] * 5, [1] * 11, [0] * 13, [1, 1, [0] * 10]):
            with self.assertRaises((ValueError, TypeError)), closing(self.trial()) as t:
                t.step(bad)
        for bad in (True, np.bool_(True), float("nan"), -(2**63), 1.01, float("inf")):
            self.assertFalse(valid_action([bad, *HOLD[1:]]))
            self.assertFalse(valid_action([*HOLD[:-1], bad]))
        self.assertFalse(valid_action([*HOLD[:-1], 0.050001]))

    def test_increment_applied_over_fifty_milliseconds(self):
        with closing(self.trial()) as t:
            before = t.data.ctrl.copy()
            targets = []
            tick = t._integrate

            def record():
                targets.append(t.data.ctrl.copy())
                tick()

            t._integrate = record
            step = [0, -0.015, -0.002, 0.017, 0] * 2
            t.step([1, 1, *step])
            self.assertTrue(t.grasped)
            self.assertFalse(t.done, t.reason)
            expected = before + np.asarray(step) * np.arange(1, 51)[:, None] / 50
            np.testing.assert_allclose(targets, expected, rtol=0, atol=1e-12)
            t.step([0] * 12)
            np.testing.assert_allclose(t.data.ctrl, expected[-1], rtol=0, atol=1e-12)
            self.assertAlmostEqual(t.data.time, 0.1)

    def test_grasp_lock_and_release(self):
        with closing(self.trial()) as t:
            self.assertLess(max(abs(v) for v in calibration(t).values()), 0.01)
            t.step([1, 0] + [0] * 10)
            self.assertTrue(t.data.eq_active[t.stand])
            self.assertFalse(t.grasped)
            t.step([0, 0, 0.001] + [0] * 9)
            self.assertEqual(t.reason, "unsecured")
        with closing(self.trial()) as t:
            t.step(HOLD)
            self.assertFalse(t.data.eq_active[t.stand])
            t.step([-1, 1] + [0] * 10)
            self.assertEqual(t.reason, "released")
            self.assertEqual(t.closed, [False, True])
            self.assertFalse(t.grasped)
            with self.assertRaises(RuntimeError):
                t.step(HOLD)

    def test_opposed_force_and_twist_limits(self):
        probes = dict(scripts(np.array(self.arm["home"])))
        for key in ("wrist_twist", "opposed_pan", "fast_roll"):
            with self.subTest(key), closing(self.trial()) as t:
                for a in probes[key]:
                    t.step(a)
                    if t.done:
                        break
                self.assertTrue(t.lifted)
                self.assertFalse(t.result()["success"])
                self.assertEqual(
                    t.reason, "workspace_limit" if key == "fast_roll" else "handle_overload"
                )
                if key == "wrist_twist":
                    self.assertLess(t.max_load, 4)
                    self.assertGreater(t.max_moment, 0.18)
                if key == "opposed_pan":
                    self.assertGreater(t.max_load, 4)
                    self.assertLess(max(np.abs(t.wrist_loads())), 2)

    def test_forward_derivative_uses_quantized_encoders_only(self):
        with closing(self.trial()) as t:
            q = t.data.ctrl.copy()
            q[1] -= 0.07
            q[8] += 0.04
            jac = np.asarray(t.pad_jacobians(q))
            self.assertEqual(jac.shape, (2, 6, 5))

            def pose(values):
                d = mj.MjData(t.model)
                d.qpos[t.drive.positions] = values
                mj.mj_kinematics(t.model, d)
                rotations = d.xmat[t.adapters].reshape(2, 3, 3)
                return d.xpos[t.adapters] - 0.070 * rotations[:, :, 2], rotations

            delta = 1e-6
            ref = pose(q)[1]
            for i in range(10):
                arm = i // 5
                e = np.eye(10)[i] * delta
                plus, R = pose(q + e)
                minus, S = pose(q - e)
                skew = (R[arm] - S[arm]) @ ref[arm].T
                rotation = skew[[2, 0, 1], [1, 2, 0]]
                result = np.r_[1000 * (plus - minus)[arm], rotation] / (2 * delta)
                np.testing.assert_allclose(result, jac[arm, :, i % 5], rtol=0, atol=6e-6)
            # Changing unobserved qpos must have no effect on a fixed encoder packet.
            t.data.qpos[7] += 0.01
            t.data.qpos[t.drive.positions] += 0.0004
            np.testing.assert_array_equal(t.pad_jacobians(q), jac)

    def test_unsupported_conditions_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            kwargs = {
                "out": Path(root) / "unwritten",
                "task": MARBLE,
                "track": "servo",
                "policy": "agent",
                "model": "test/stub",
                "camera_only": True,
            }
            for change in (
                {"robot": "yam"},
                {"robot": "carriage"},
                {"camera_only": False},
                {"images": "never"},
                {"policy": "oracle", "model": None},
            ):
                with self.subTest(change), self.assertRaises(ValueError):
                    run(**(kwargs | change))
                self.assertFalse(kwargs["out"].exists())

    def test_tool_validation(self):
        with closing(self.trial()) as t, patch.object(ServoTrial, "image", return_value=IMAGE):
            t.robot = "urdf"
            obs = observation(t, "servo", "", 598, None, True, task=MARBLE, camera_only=True)
            self.assertEqual([x["name"] for x in tools_for(obs)], ["servo", "stop"])
            kwargs = {
                "left_grip": 1,
                "right_grip": 1,
                "left_mrad": [1, 2, 3, 4, 5],
                "right_mrad": [6, 7, 8, 9, 10],
                "ticks": 2,
            }
            result = commands(obs, "servo", kwargs)
            self.assertEqual(result, [[1, 1, *[i / 1000 for i in range(1, 11)]]] * 2)
            for change in (
                {"ticks": 3},
                {"left_mrad": [0] * 4},
                {"left_mrad": [0] * 6},
                {"left_mrad": [float("nan")] * 5},
                {"left_mrad": [True] * 5},
                {"right_mrad": [51] * 5},
                {"left_grip": True},
                {"tilt": 1},
            ):
                with self.subTest(change), self.assertRaises(ValueError):
                    commands(obs, "servo", kwargs | change)
            with self.assertRaises(ValueError):
                commands(obs, "pick_up", {})

    def test_agent_to_replay_without_ik(self):
        step = [0, -14, -2, 16, 0]
        moves = [
            call("servo", left_grip=1, right_grip=1, left_mrad=step, right_mrad=step, ticks=4),
            call("stop"),
        ] * 2
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ServoTrial, "image", return_value=IMAGE),
            patch.object(TwoArms, "command", side_effect=AssertionError("IK")),
            patch.object(TwoArms, "loaded_command", side_effect=AssertionError("IK")),
            patch.object(ArmDrive, "solve_pose", side_effect=AssertionError("IK")),
            patch("reasoning_bench.providers.resolve") as resolve,
        ):
            root = Path(tmp)
            resolve.return_value.decide.side_effect = moves
            stats = run(
                out=root,
                task=MARBLE,
                track="servo",
                maze="runoff",
                ball="paired",
                camera_only=True,
                policy="agent",
                model="codex/test",
                save_frames=True,
                progress=False,
            )
            self.assertEqual(stats["track"], "servo")
            self.assertEqual(stats["mean_actions"], 4)
            self.assertEqual(len(replay(root)), 2)
            self.assertEqual(audit(root)["calls"], 4)
            prompts = [
                json.loads(c.kwargs["prompt"]) for c in resolve.return_value.decide.call_args_list
            ]
            self.assertEqual(prompts[0], prompts[2])
            self.assertEqual(prompts[1]["image_times_ms"], [100, 150, 200])
            robot = prompts[1]["measurements"]["robot"]
            self.assertEqual(len(robot["target_rad"]), 10)
            self.assertAlmostEqual(robot["target_rad"][1], 0.65 - 0.014 * 4)
            self.assertEqual(np.shape(robot["pad_jacobian"]), (2, 6, 5))
            rows = read_run(root)[1]
            rows[0]["actions"][0][-1] = 0.055
            (root / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "Inconsistent episode"):
                read_run(root)
